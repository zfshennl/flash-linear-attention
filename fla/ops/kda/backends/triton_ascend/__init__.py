# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triton-Ascend Ascend NPU backend for KDA (Kimi Delta Attention) ops."""

from __future__ import annotations

from fla.ops.backends import BaseBackend


def _reject_gva(**kwargs):
    """Reject GVA (HV != H).

    The Ascend KDA kernels are head-only (they launch ``B * H`` programs and index
    ``i_h = i_bh % H``), so they silently miscompute when ``v`` carries more heads
    than ``q``/``k`` (i.e. grouped-value attention, ``HV > H``). The shared sub-ops
    that mix ``q``/``k`` (``H`` heads) and ``v`` (``HV`` heads) reject here so that
    dispatch falls back to the default implementation instead of corrupting results.
    """
    q = kwargs.get('q')
    k = kwargs.get('k')
    v = kwargs.get('v')
    ref = q if q is not None else k
    if (ref is not None and v is not None
            and ref.ndim >= 3 and v.ndim >= 3
            and v.shape[2] != ref.shape[2]):
        return False, "triton_ascend KDA kernels do not support GVA (HV != H)"
    return True, None


class TritonAscendKDABackend(BaseBackend):
    """Ascend NPU backend for KDA-specific sub-ops with NPU perf benefits.

    Routes only the KDA sub-ops whose Ascend ports carry a real NPU performance
    benefit over the CUDA default: the intra-chunk solve (scale-fused dots, 2D
    grid) and the fused backward ``wy_dqkg`` (transposed state layout). Other
    sub-ops (gate activation, ``dAv``, WY recompute) run the CUDA default on NPU.

    Shared sub-ops (``chunk_gated_delta_rule_fwd_h``/``bwd_dhu``,
    ``chunk_local_cumsum``, l2norm, ``fused_beta_sigmoid``) are handled by their
    own dispatched ascend backends and are not duplicated here.

    Limitations (verifier-rejected -> dispatch falls back to the default impl):
      - GVA (``HV != H``): the Ascend KDA kernels are head-only. Sub-ops mixing
        ``q``/``k`` [H] and ``v`` [HV] reject when ``HV != H``.
      - ``cp_context`` (context parallel): no Ascend cp backend; unsupported on NPU.
    """

    backend_type = "triton_ascend"
    package_name = None
    env_var = None
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_NPU
        return IS_NPU

    def chunk_kda_fwd_intra_verifier(self, *args, **kwargs):
        return _reject_gva(**kwargs)

    def chunk_kda_fwd_intra(self, *args, **kwargs):
        from fla.ops.kda.backends.triton_ascend.chunk_intra import chunk_kda_fwd_intra_npu
        return chunk_kda_fwd_intra_npu(*args, **kwargs)

    def chunk_kda_bwd_intra_verifier(self, *args, **kwargs):
        return _reject_gva(**kwargs)

    def chunk_kda_bwd_intra(self, *args, **kwargs):
        from fla.ops.kda.backends.triton_ascend.chunk_intra import chunk_kda_bwd_intra_npu
        return chunk_kda_bwd_intra_npu(*args, **kwargs)

    def chunk_kda_bwd_wy_dqkg_fused_verifier(self, *args, **kwargs):
        return _reject_gva(**kwargs)

    def chunk_kda_bwd_wy_dqkg_fused(self, *args, **kwargs):
        from fla.ops.kda.backends.triton_ascend.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused_npu
        return chunk_kda_bwd_wy_dqkg_fused_npu(*args, **kwargs)
