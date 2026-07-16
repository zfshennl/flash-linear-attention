# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""KDA backward kernels adapted for triton-ascend on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autotune_cache_kwargs




@triton.autotune(
    configs=[triton.Config({'BK': 32, 'BV': 32})],
    key=['BT', 'TRANSPOSE_STATE'],
    **autotune_cache_kwargs,
)
@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'stride_hz'])
def chunk_kda_bwd_kernel_wy_dqkg_fused(
    q,              # [B, T, H, K]
    k,              # [B, T, H, K]
    v,              # [B, T, H, V]
    v_new,          # [B, T, H, V]
    g,              # [B, T, H, K]
    beta,           # [B, T, H]
    A,              # [B, T, H, BT]
    h,              # [1, 128, H, K, V]
    do,             # [B, T, H, V]
    dh,             # [B, 128, H, K, V]
    dq,             # [B, T, H, K]
    dk,             # [B, T, H, K]
    dv,             # [B, T, H, V], input
    dv2,            # [B, T, H, V], output
    dg,             # [B, T, H, K]
    db,             # [B, T, H]
    dA,             # [B, T, H, BT]
    cu_seqlens,     # [4]
    chunk_indices,  # [128, 2]
    scale,          # float
    T,              # int
    scalar,         # float
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    TRANSPOSE_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    stride_hz,      # int, = B*T (non-varlen) or total_len (varlen)
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_last = (o_t == min(T, i_t * BT + BT) - 1)

    q += (i_h * stride_hz + bos) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    v_new += (i_h * stride_hz + bos) * V
    g += (bos * H + i_h) * K
    beta += i_h * stride_hz + bos
    A += (i_h * stride_hz + bos) * BT
    h += (i_tg * H + i_h) * K*V
    do += (i_h * stride_hz + bos) * V
    dh += (i_tg * H + i_h) * K*V
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V
    dv2 += (bos * H + i_h) * V
    dg += (bos * H + i_h) * K
    db += i_h * stride_hz + bos
    dA += (i_h * stride_hz + bos) * BT

    BT_arange = i_t * BT + tl.arange(0, BT)
    BT_arange_zero_offset = tl.arange(0, BT)
    BT_mask = (BT_arange < T) & (BT_arange >= 0)
    BT_mask_zero_offset = (BT_arange_zero_offset < BT) & (BT_arange_zero_offset >= 0)
    p_beta = beta + BT_arange
    b_beta = tl.load(p_beta, mask = BT_mask, other = 0.)

    p_A = A + BT_arange_zero_offset[:, None] + BT * BT_arange
    b_A = tl.load(p_A, mask = BT_mask_zero_offset[:, None] & BT_mask[None, :], other = 0.)

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        p_k = tl.make_block_ptr(k, (T, K), (H*K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_g = tl.make_block_ptr(g, (T, K), (H*K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_g = tl.load(p_g, boundary_check=(0, 1), padding_option="zero").to(tl.float32)

        p_gn = g + (min(T, i_t * BT + BT) - 1).to(tl.int64) * H*K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)
        b_gn = tl.where(m_k, b_gn, 0)

        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw = tl.zeros([BT, BK], dtype=tl.float32)
        b_dgk = tl.zeros([BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            BV_arange = i_v * BV + tl.arange(0, BV)
            BV_mask = (BV_arange < V) & (BV_arange >= 0)
            p_v_new = v_new + BT_arange[:, None] * V + BV_arange
            p_do = do + BT_arange[:, None] * V + BV_arange
            if TRANSPOSE_STATE:
                p_h = tl.make_block_ptr(h, (V, K), (K, 1), (i_v * BV, i_k * BK), (BV, BK), (1, 0))
                p_dh = tl.make_block_ptr(dh, (V, K), (K, 1), (i_v * BV, i_k * BK), (BV, BK), (1, 0))
            else:
                p_h = tl.make_block_ptr(h, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
                p_dh = tl.make_block_ptr(dh, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
            p_dv = dv + BT_arange[:, None] * H*V + BV_arange
            # [BT, BV]
            b_v_new = tl.load(p_v_new, mask= BT_mask[:,None] & BV_mask[None, :])
            b_v_new = tl.where(BT_mask[:,None] & BV_mask[None, :], b_v_new, 0)
            b_do = tl.load(p_do, mask= BT_mask[:,None] & BV_mask[None, :])
            b_do = tl.where(BT_mask[:,None] & BV_mask[None, :], b_do, 0)
            # [BV, BK]
            b_h = tl.load(p_h, boundary_check=(0, 1))
            b_dh = tl.load(p_dh, boundary_check=(0, 1))
            # [BT, BV]
            b_dv = tl.load(p_dv, mask= BT_mask[:,None] & BV_mask[None, :])

            b_dgk += tl.sum(b_h * b_dh, axis=0)
            b_dq += tl.dot(b_do, b_h.to(b_do.dtype)) * scalar
            b_dk += tl.dot(b_v_new, b_dh.to(b_v_new.dtype)) * scalar
            b_dw += tl.dot(b_dv.to(b_v_new.dtype), b_h.to(b_v_new.dtype)) * scalar
            tl.debug_barrier()  # DO NOT REMOVE THIS LINE!
            if i_k == 0:
                p_v = v + BT_arange[:, None] * H*V + BV_arange
                p_dv2_block = tl.make_block_ptr(dv2, (T, V), (H*V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

                b_v = tl.load(p_v, mask = BT_mask[:, None] & BV_mask[None, :], other = 0.0)

                b_dA += tl.dot(b_dv, tl.trans(b_v))  * scalar

                b_dvb = tl.dot(b_A, b_dv)
                b_dv2 = b_dvb * b_beta[:, None]
                b_db += tl.sum(b_dvb * b_v, 1)
                casted_b_dv2 = b_dv2.to(p_dv2_block.dtype.element_ty)
                tl.store(p_dv2_block, casted_b_dv2, boundary_check=(0, 1))

        b_gk_exp = tl.math.exp2(b_g)
        b_gb = b_gk_exp * b_beta[:, None]
        b_dgk *= tl.math.exp2(b_gn)
        b_dq = b_dq * b_gk_exp * scale
        b_dk = b_dk * tl.where(m_t[:, None], tl.math.exp2(b_gn[None, :] - b_g), 0)

        b_kg = b_k * b_gk_exp

        b_dw = -b_dw.to(b_A.dtype)
        b_dA += tl.dot(b_dw, tl.trans(b_kg.to(b_A.dtype))) * scalar

        b_dkgb = tl.dot(b_A, b_dw)
        b_db += tl.sum(b_dkgb * b_kg, 1)

        p_q = tl.make_block_ptr(q, (T, K), (K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_kdk = b_k * b_dk
        b_dgk += tl.sum(b_kdk, axis=0)
        b_dg = b_q * b_dq - b_kdk + m_last[:, None] * b_dgk + b_kg * b_dkgb * b_beta[:, None]
        b_dk = b_dk + b_dkgb * b_gb

        p_dq_block = tl.make_block_ptr(dq, (T, K), (H*K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dk_block = tl.make_block_ptr(dk, (T, K), (H*K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dg_block = tl.make_block_ptr(dg, (T, K), (H*K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))

        casted_b_dq = b_dq.to(p_dq_block.dtype.element_ty)
        tl.store(p_dq_block, casted_b_dq, boundary_check=(0, 1))
        casted_b_dk = b_dk.to(p_dk_block.dtype.element_ty)
        tl.store(p_dk_block, casted_b_dk, boundary_check=(0, 1))
        casted_b_dg = b_dg.to(p_dg_block.dtype.element_ty)
        tl.store(p_dg_block, casted_b_dg, boundary_check=(0, 1))

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
    b_dA = tl.where(m_A, b_dA * b_beta[None, :], 0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
    b_dA = tl.where(m_A, -b_dA, 0)

    p_dA = tl.make_block_ptr(dA, (T, BT), (BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    p_db = tl.make_block_ptr(db, (T,), (1,), (i_t * BT,), (BT,), (0,))
    casted_b_dA = b_dA.to(p_dA.dtype.element_ty)
    tl.store(p_dA, casted_b_dA, boundary_check=(0, 1))
    casted_b_db = b_db.to(p_db.dtype.element_ty)
    tl.store(p_db, casted_b_db, boundary_check=(0,))




def chunk_kda_bwd_wy_dqkg_fused_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    transpose_state_layout: bool = False,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq = torch.empty_like(q, dtype=torch.float)
    dk = torch.empty_like(k, dtype=torch.float)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float)
    scalar = 1.0

    stride_hz = B * T
    beta_t = torch.permute(beta, (2, 0, 1)).contiguous()
    A_t = torch.permute(A, (2, 0, 1, 3)).contiguous()
    v_new_t = torch.permute(v_new, (2, 0, 1, 3)).contiguous()
    do_t = torch.permute(do, (2, 0, 1, 3)).contiguous()
    q_t = torch.permute(q, (2, 0, 1, 3)).contiguous()

    dA_t = torch.zeros([H, B, T, BT], dtype=torch.float32, device=q.device)
    db_t = torch.zeros([H, B, T], dtype=torch.float32, device=q.device)


    grid = (NT, B * H)
    chunk_kda_bwd_kernel_wy_dqkg_fused[grid](
        q=q_t,
        k=k,
        v=v,
        v_new=v_new_t,
        g=g,
        beta=beta_t,
        A=A_t,
        h=h,
        do=do_t,
        dh=dh,
        dq=dq,
        dk=dk,
        dv=dv,
        dv2=dv2,
        dg=dg,
        db=db_t,
        dA=dA_t,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        scalar=scalar,
        H=H,
        K=K,
        V=V,
        BT=BT,
        TRANSPOSE_STATE=transpose_state_layout,
        stride_hz=stride_hz,
    )
    db = torch.permute(db_t, (1, 2, 0)).contiguous()
    dA = torch.permute(dA_t, (1, 2, 0, 3)).contiguous()

    dv = dv2
    return dq, dk, dv, db, dg, dA
