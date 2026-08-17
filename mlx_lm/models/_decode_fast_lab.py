"""Lab shim routing decode-shape ops through omlx.custom_kernels.decode_fast.

Backs the ws-f lab hooks with the omlx native primitives (omlx-side ports of
ml-explore/mlx#4294 decode SDPA, #4295 fused residual+RMSNorm, and #4297
fused RoPE(K)+KV-append) when the omlx package is importable and its
extension is built. Each decode_fast wrapper keeps its own shape/dtype
predicate and composed fallback, so call sites stay simple and a miss is
never a correctness risk.

Gate: MLXLM_DECODE_FAST=0 disables (default on when the extension exists).
"""

import os

import mlx.core as mx

_ENABLED = os.environ.get("MLXLM_DECODE_FAST", "1") != "0"

try:
    from omlx.custom_kernels.decode_fast import fast as _odf

    _AVAILABLE = bool(_odf.NATIVE_AVAILABLE)
except Exception:  # omlx not installed / extension not built
    _odf = None
    _AVAILABLE = False


def available() -> bool:
    return _ENABLED and _AVAILABLE


def rms_norm_residual(x, weight, residual, eps):
    """Return (rms_norm(x + residual) * weight, x + residual), one dispatch."""
    return _odf.rms_norm_residual(x, weight, residual, eps)


def sdpa_decode(q, k, v, scale):
    """Decode SDPA (query length <= 8) with the #4294 kernels."""
    return _odf.sdpa_decode(q, k, v, scale, causal=False)


def rope_kv_append(keys, values, key_cache, value_cache, offset, rope):
    """Fused RoPE(K) + KV cache append (#4297) for single-token decode."""
    return _odf.rope_kv_append(
        keys,
        values,
        key_cache,
        value_cache,
        offset,
        rope.dims,
        traditional=rope.traditional,
        base=rope.base,
        scale=getattr(rope, "scale", 1.0) or 1.0,
    )
