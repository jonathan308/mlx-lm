"""Lab-only shim for fused RoPE(K)+KV-append in KVCache (ws-f).

Gated behind MLXLM_FUSED_ROPE_KV=1. Two backends:
  - built-in mx.fast.rope_kv_append (ws-f mlx build): proper primitive with
    slice-update donation semantics.
  - prototype mx.fast.metal_kernel (shared env): mutates the cache buffers in
    place through a const_cast (invisible to the scheduler), so the caller
    must mx.eval the returned token before the caches are read. This pays
    ~7.6us/node extra CPU dispatch vs a built-in primitive.

Nothing here runs unless the env var is set.
"""

import math
import os

import mlx.core as mx

from . import _decode_fast_lab

_ENABLED = os.environ.get("MLXLM_FUSED_ROPE_KV", "0") == "1"
_BUILTIN = hasattr(mx.fast, "rope_kv_append")

_HEADER = """
#include <metal_math>
using namespace metal;
"""

# Mirrors rope_single bit for bit; validated bit-identical vs composed ops.
_SOURCE = """
    uint x = thread_position_in_grid.x;
    uint m = thread_position_in_grid.y;  // b * H + h

    int dh = dims / 2;
    int kh = dk / 2;
    int vh = (dv + 1) / 2;

    device T* kc = const_cast<device T*>(k_cache);
    device T* vc = const_cast<device T*>(v_cache);

    if (x < uint(dh)) {
      float d = static_cast<float>(x) / static_cast<float>(dh);
      float inv_freq = metal::exp2(-d * base_log2);
      float L = scale * static_cast<float>(offset);
      float theta = L * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      uint i1, i2;
      if (traditional) {
        i1 = 2 * x;
        i2 = i1 + 1;
      } else {
        i1 = x;
        i2 = x + uint(dh);
      }
      size_t kr = size_t(m) * uint(dk);
      size_t cw = size_t(m) * uint(kc_row) + size_t(offset) * uint(dk);
      float x1 = static_cast<float>(k_in[kr + i1]);
      float x2 = static_cast<float>(k_in[kr + i2]);
      kc[cw + i1] = static_cast<T>(x1 * costheta - x2 * sintheta);
      kc[cw + i2] = static_cast<T>(x1 * sintheta + x2 * costheta);
    } else if (x < uint(kh)) {
      uint j = uint(dims) + 2 * (x - uint(dh));
      size_t kr = size_t(m) * uint(dk);
      size_t cw = size_t(m) * uint(kc_row) + size_t(offset) * uint(dk);
      if (j < uint(dk)) {
        kc[cw + j] = k_in[kr + j];
        if (j + 1 < uint(dk)) {
          kc[cw + j + 1] = k_in[kr + j + 1];
        }
      }
    } else if (x < uint(kh + vh)) {
      uint j = 2 * (x - uint(kh));
      size_t vr = size_t(m) * uint(dv);
      size_t vw = size_t(m) * uint(vc_row) + size_t(offset) * uint(dv);
      vc[vw + j] = v_in[vr + j];
      if (j + 1 < uint(dv)) {
        vc[vw + j + 1] = v_in[vr + j + 1];
      }
    }
    if (x == 0 && m == 0) {
      done[0] = 0.0f;
    }
"""

_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="rope_kv_append_single_lab",
            input_names=[
                "k_in", "v_in", "k_cache", "v_cache", "offset", "scale",
                "base_log2", "dims", "dk", "dv", "kc_row", "vc_row",
            ],
            output_names=["done"],
            header=_HEADER,
            source=_SOURCE,
        )
    return _kernel


def _proto_append(k, v, kc, vc, offset, dims, traditional, base, scale):
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    T_max = kc.shape[2]
    scalars = [
        mx.array(offset, mx.int32),
        mx.array(scale, mx.float32),
        mx.array(math.log2(base), mx.float32),
        mx.array(dims, mx.int32),
        mx.array(Dk, mx.int32),
        mx.array(Dv, mx.int32),
        mx.array(T_max * Dk, mx.int64),
        mx.array(T_max * Dv, mx.int64),
    ]
    dim0 = Dk // 2 + (Dv + 1) // 2
    dim0 = ((dim0 + 31) // 32) * 32
    (done,) = _get_kernel()(
        inputs=[k.reshape(B * H, Dk), v.reshape(B * H, Dv), kc, vc, *scalars],
        output_shapes=[(1,)],
        output_dtypes=[mx.float32],
        grid=(dim0, B * H, 1),
        threadgroup=(min(dim0, 1024), 1, 1),
        template=[("T", k.dtype), ("traditional", traditional)],
    )
    return done


def fused_rope_kv_enabled():
    return _ENABLED


def try_fused_append(cache, keys, values, prev, rope):
    """Attempt the fused append on a KVCache. Returns True if the fused path
    was taken (cache.keys/values updated in place or rebound to the updated
    caches; the caller owns incrementing cache.offset).
    """
    if not _ENABLED:
        return False
    if _decode_fast_lab.available():
        # Preferred backend: omlx decode_fast native primitive (#4297 port) —
        # a proper primitive, no const_cast, no forced mid-graph eval.
        cache.keys, cache.values = _decode_fast_lab.rope_kv_append(
            keys, values, cache.keys, cache.values, prev, rope
        )
        return True
    if _BUILTIN:
        cache.keys, cache.values = mx.fast.rope_kv_append(
            keys,
            values,
            cache.keys,
            cache.values,
            prev,
            rope.dims,
            traditional=rope.traditional,
            base=rope.base,
            scale=rope.scale,
        )
        return True
    done = _proto_append(
        keys,
        values,
        cache.keys,
        cache.values,
        prev,
        rope.dims,
        rope.traditional,
        rope.base,
        rope.scale,
    )
    # The prototype mutates the caches in place invisibly to the scheduler;
    # force the write to be committed before the attention read is encoded.
    mx.eval(done)
    return True
