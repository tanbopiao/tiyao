#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提要 tiyao — 免训练上下文扩展的参考实现（Pack + Pick + LogN）。

铭文：记事者必提其要，纂言者必钩其玄。——韩愈《进学解》
（体系姊妹篇「钩玄 gouxuan」取下联；本篇取上联：Pick 提其要，Pack 纂言纳之。）

方法来源：PickPack: Scaling Context Extension to Millions of Tokens with Sparse
Attention (Agrawal, Thaker, Ranjan, Dixit, Desai; arXiv:2612.01902v1, 2026-12-01)。
本模块为独立重写的纯 PyTorch 参考实现，无上游代码血缘；上游加速依赖 Hopper GPU
的 FlashAttention 内核，本实现不复制其速度优势，只复现算法语义。

三个算子（公式编号均指原论文）：
  Pack   —— Jet-Long 位置映射（式 5）：局部窗口内保持原位，窗口外按 G=ceil(L/W)
            分组，把每对 query-key 的相对位置压回训练窗口 [0, W-1]（式 4 有效性）。
  Pick   —— BLASST 式在线跳块（式 8-10）：用映射后分数的块内行最大值与已保留块
            的运行最大值之差判定，max_r(m_r - s_r) >= log(lambda) 则保留该块。
  LogN   —— 查询侧缩放（式 11-12）：tau(i) = max(1, log(i+1)/log W)，只乘查询行，
            窗口内恒为 1，不改变映射有效性。

用法：
  from tiyao import pickpack_attention, dense_pack_attention, calibrate_lambda
  O = pickpack_attention(q, k, v, W=window, lam=lam)        # q,k,v: (B,H,L,D)
  O_ref = dense_pack_attention(q, k, v, W=window)           # 同映射的稠密参考

MCP 服务（零额外依赖，torch 仅在注意力工具中按需导入）：
  python tiyao.py mcp          # JSON-RPC 2.0 over stdio
  python tiyao.py selftest     # 快速自检

许可：MIT。致谢与上游取舍见 README。
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Pack：Jet-Long 位置映射（式 5）——纯 Python，无 torch 依赖
# ---------------------------------------------------------------------------


def jet_long_group(L: int, W: int) -> int:
    """G = ceil(L / W)。L <= W 时 G=1（无扩展）。"""
    if L <= 0 or W <= 0:
        raise ValueError("L and W must be positive")
    return -(-L // W)


def jet_long_displacement(i: int, j: int, W: int, w: int, G: int) -> int:
    """单对 (i, j) 的映射后相对位移（式 5）。

    局部窗口（i - j < w）：原位，位移 i - j；
    窗口外：分组位移 floor(i/G) - floor(j/G)。
    """
    if i - j < w:
        return i - j
    return i // G - j // G


def jet_long_valid(L: int, W: int, w: int) -> bool:
    """全量校验式 4：对一切因果对 0<=j<=i<L，0 <= phi_q - phi_k <= W-1。"""
    G = jet_long_group(L, W)
    for i in range(L):
        lo = max(0, i - w + 1)  # 局部位移范围 [max(0,i-w+1)-? .. i] 上限 i
        # 局部：位移 i-j ∈ [0, min(w-1, i)] ⊆ [0, W-1]（因 w <= W）
        if i - lo > W - 1:
            return False
        # 窗口外：j ∈ [0, i-w]，位移 floor(i/G)-floor(j/G) ∈ [0, W-1]
        if i - w >= 0:
            hi = i // G - (i - w) // G  # j 越小位移越大，j=0 最大；j=i-w 最小
            if i // G - 0 > W - 1 or hi < 0:
                return False
    return True


def jet_long_displacement_range(L: int, W: int, w: int) -> Dict[str, int]:
    """映射后位移的全域范围（供 MCP 工具与测试用，不展开 L^2 矩阵）。"""
    G = jet_long_group(L, W)
    lo, hi = None, None
    for i in range(L):
        for j in (0, i):  # 位移在 j 维单调（分组整除），端点即可
            if j > i:
                continue
            d = jet_long_displacement(i, j, W, w, G)
            lo = d if lo is None else min(lo, d)
            hi = d if hi is None else max(hi, d)
        j_mid = max(0, i - w)
        d = jet_long_displacement(i, j_mid, W, w, G)
        lo = min(lo, d)
        hi = max(hi, d)
    return {"min": lo, "max": hi, "G": G}


# ---------------------------------------------------------------------------
# LogN 缩放（式 11）
# ---------------------------------------------------------------------------


def logn_factor(i: int, W: int) -> float:
    """tau(i) = max(1, log(i+1) / log W)。窗口内（i+1 <= W）恒为 1。"""
    if W <= 1:
        return 1.0
    return max(1.0, math.log(i + 1) / math.log(W))


# ---------------------------------------------------------------------------
# Pick：BLASST 式在线跳块判据（式 9-10）——纯 Python，作用于分数瓦片
# ---------------------------------------------------------------------------


def pick_decide(
    tile_max: List[float],
    running_max: List[float],
    lam: float,
) -> Tuple[bool, List[float]]:
    """式 9-10。tile_max/running_max 为查询块内各行的块内最大分数与运行最大值。

    返回 (是否保留, 更新后的运行最大值)。保留当且仅当
    max_r(tile_max[r] - running_max[r]) >= log(lam)。
    """
    if not (0.0 < lam < 1.0):
        raise ValueError("lam must be in (0, 1)")
    log_lam = math.log(lam)
    gap = max(tm - rm for tm, rm in zip(tile_max, running_max))
    keep = gap >= log_lam
    if keep:
        running_max = [max(rm, tm) for rm, tm in zip(running_max, tile_max)]
    return keep, running_max


def calibrate_lambda(
    score_fn,
    n_tiles: int,
    head_dim_rows: int,
    target_sparsity: float,
    lo: float = 1e-6,
    hi: float = 1.0 - 1e-9,
    iters: int = 40,
) -> float:
    """按目标稀疏率二分校准 lambda（论文附录 A 的按任务校准思路的简化版）。

    score_fn(lam) -> sparsity：给定阈值返回稀疏率。lambda 增大 -> 保留更多 ->
    稀疏率下降，单调，可二分。
    """
    if not 0.0 <= target_sparsity <= 1.0:
        raise ValueError("target_sparsity in [0, 1]")
    for _ in range(iters):
        mid = (lo + hi) / 2
        s = score_fn(mid)
        if s > target_sparsity:
            hi = mid  # 太稀 -> 提高 lambda
        else:
            lo = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# RoPE 与注意力（torch 路径）
# ---------------------------------------------------------------------------

_TORCH_ERR = "tiyao 的注意力路径需要 torch：pip install torch --index-url https://download.pytorch.org/whl/cpu"


def _torch():
    try:
        import torch

        return torch
    except ImportError as e:  # pragma: no cover
        raise ImportError(_TORCH_ERR) from e


def rope_angles(d_head: int, base: float = 10000.0):
    """每对维度的旋转角频率 theta_t = base^(-2t/d)。"""
    t = _torch().arange(0, d_head // 2, dtype=_torch().float32)
    return base ** (-2.0 * t / d_head)


def rope_apply(x, pos, base: float = 10000.0):
    """对 (..., L, D) 的 x 施加 RoPE，pos: (L,) 位置（或映射后位置）。

    采用块状（NeoX 风格）旋转，且旋转角取 -pos*theta，使得
    rope_apply(q, a) · rope_apply(k, b) = q^T R_{(a-b)theta} k：
    分数由相对位移 delta = a - b 决定，与论文式 8 的 R_{phi_q - phi_k} 一致；
    等价地 rope_apply(q, a-b) · k 给出同一分数（RoPE 等价性，见 tests）。
    """
    torch = _torch()
    theta = rope_angles(x.shape[-1], base).to(x.device, x.dtype)  # (D/2,)
    ang = pos.to(x.device, x.dtype)[..., None] * theta  # (L, D/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return _torch().cat(
        [x1 * cos + x2 * sin, x2 * cos - x1 * sin], dim=-1
    )


def _logn_scale(q, W: int):
    """式 11-12：按查询位置缩放 q。q: (B,H,L,D)。"""
    torch = _torch()
    L = q.shape[-2]
    tau = _torch().tensor(
        [logn_factor(i, W) for i in range(L)], device=q.device, dtype=q.dtype
    )
    return q * tau[None, None, :, None]


def _default_local_window(W: int, block_size: int) -> int:
    """默认局部窗口：block_size 对齐、严格小于 W，兜底 W//2。"""
    w = (W // 2 // block_size) * block_size
    if w < block_size:
        w = block_size
    if w >= W:
        w = max(1, W // 2)
    return w


def _block_masks(qs: int, qe: int, ks: int, ke: int, w: int):
    """查询块 [qs,qe) x 键块 [ks,ke) 的局部窗口掩码与因果掩码（torch）。

    local[i,j] = (i-j) < w：局部对用原位位置，其余对用 Pack 分组位置。
    """
    torch = _torch()
    i = torch.arange(qs, qe)[:, None]
    j = torch.arange(ks, ke)[None, :]
    local = (i - j) < w
    causal = j <= i
    return local, causal


def _rope_split(q, k, G: int, base: float = 10000.0):
    """可分离 RoPE：同一序列各备两套旋转位置。

    局部对用原位 pos=i，窗口外对用分组位置 pos=i//G（式 5 的两种 phi）。
    返回 (q_loc, k_loc, q_rem, k_rem)。
    """
    torch = _torch()
    L = q.shape[-2]
    pos = torch.arange(L, device=q.device)
    pos_g = pos // G
    return (
        rope_apply(q, pos, base),
        rope_apply(k, pos, base),
        rope_apply(q, pos_g, base),
        rope_apply(k, pos_g, base),
    )


def pickpack_attention(
    q,
    k,
    v,
    W: int,
    w: Optional[int] = None,
    lam: float = 0.05,
    block_size: int = 128,
    use_logn: bool = True,
    base: float = 10000.0,
    return_stats: bool = False,
):
    """PickPack 预填注意力（算法 1 的参考实现）。

    q, k, v: (B, H, L, D)。W: 训练窗口；w: 局部窗口（默认 W//2 且对齐 block_size）；
    lam: Pick 阈值（式 9）；block_size: 查询/键分块大小。
    返回 (B, H, L, D) 输出；return_stats=True 时附稀疏率等统计。
    """
    torch = _torch()
    B, H, L, D = q.shape
    if L <= W:  # 窗口内：恒等映射 + tau=1，退化为普通注意力
        return _dense_attention(q, k, v, base, logn=False, W=W)
    G = jet_long_group(L, W)
    if w is None:
        w = _default_local_window(W, block_size)
    if w >= W:
        raise ValueError("local window w must be < W")
    if use_logn:
        q = _logn_scale(q, W)
    scale = 1.0 / math.sqrt(D)
    q_loc, k_loc, q_rem, k_rem = _rope_split(q, k, G, base)

    out = torch.empty_like(q)
    kept = 0
    total_remote = 0
    log_lam = math.log(lam)

    for qs in range(0, L, block_size):
        qe = min(qs + block_size, L)
        # ---- 局部窗口：键 j ∈ (i-w, i]，块级取 [max(0,qs-w+1), qe) ----
        ls = max(0, qs - w + 1)
        k_loc_b, k_rem_b = k_loc[:, :, ls:qe], k_rem[:, :, ls:qe]
        v_loc = v[:, :, ls:qe]
        local_m, causal_m = _block_masks(qs, qe, ls, qe, w)
        z_loc_pair = q_loc[:, :, qs:qe] @ k_loc_b.transpose(-1, -2)
        z_rem_pair = q_rem[:, :, qs:qe] @ k_rem_b.transpose(-1, -2)
        z_loc = torch.where(local_m, z_loc_pair, z_rem_pair) * scale
        z_loc = z_loc.masked_fill(~causal_m, float("-inf"))
        p_loc = torch.softmax(z_loc, dim=-1)
        o_loc = p_loc @ v_loc
        z_loc_lse = torch.logsumexp(z_loc, dim=-1)  # (B,H,bq)

        # ---- 远程键块：逐块 Pick ----
        u = torch.full((B, H, qe - qs), float("-inf"), device=q.device, dtype=q.dtype)
        l_rem = torch.zeros(B, H, qe - qs, device=q.device, dtype=q.dtype)
        o_rem = torch.zeros(B, H, qe - qs, D, device=q.device, dtype=q.dtype)
        for ks in range(0, max(ls, 0), block_size) if ls > 0 else range(0, 0, block_size):
            ke = min(ks + block_size, ls)
            if ke - 1 > qs - w:  # 混合块（含局部对）不进远程流程
                continue
            z = q_rem[:, :, qs:qe] @ k_rem[:, :, ks:ke].transpose(-1, -2) * scale
            m_tilde = z.amax(dim=-1)  # (B,H,bq)
            u_new = torch.maximum(u, m_tilde)
            keep = (m_tilde - u).amax(dim=-1) >= log_lam  # (B,H,)
            total_remote += 1
            if keep.any():
                kept += 1
                p = torch.exp(z - u_new[..., None])
                rescale = torch.exp(u - u_new)
                l_new = rescale * l_rem + p.sum(-1)
                o_new = rescale[..., None] * o_rem + p @ v[:, :, ks:ke]
                l_rem = torch.where(keep[..., None], l_new, l_rem)
                o_rem = torch.where(keep[..., None, None], o_new, o_rem)
                u = torch.where(keep[..., None], u_new, u)
        # ---- 合并（式 19）----
        # o_rem 是未归一化的远程输出（sum exp(z-u) v），权重须用 exp(u-m) 而非
        # exp(z_rem-m)；分母补 a_rem*l_rem = exp(z_rem-m)。代数上与
        # 「w_rem * (o_rem / l_rem)」的归一化写法一致，且无 0/0 风险。
        z_rem = u + torch.log(l_rem.clamp_min(1e-38))
        m_merge = torch.maximum(z_loc_lse, z_rem)
        a_loc = torch.exp(z_loc_lse - m_merge)
        a_rem = torch.exp(u - m_merge)
        out[:, :, qs:qe] = (a_loc[..., None] * o_loc + a_rem[..., None] * o_rem) / (
            a_loc + a_rem * l_rem
        )[..., None]

    if return_stats:
        stats = {
            "sparsity": 1.0 - kept / max(total_remote, 1),
            "kept_tiles": kept,
            "remote_tiles": total_remote,
            "G": G,
            "w": w,
        }
        return out, stats
    return out


def _dense_attention(q, k, v, base=10000.0, logn=False, W: int = 0):
    """原生位置稠密注意力（窗口内参考路径）。"""
    torch = _torch()
    if logn:
        q = _logn_scale(q, W)
    L = q.shape[-2]
    pos = torch.arange(L, device=q.device)
    q_r, k_r = rope_apply(q, pos, base), rope_apply(k, pos, base)
    z = q_r @ k_r.transpose(-1, -2) / math.sqrt(q.shape[-1])
    mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1)
    z = z.masked_fill(mask, float("-inf"))
    return torch.softmax(z, dim=-1) @ v


def dense_pack_attention(
    q,
    k,
    v,
    W: int,
    w: Optional[int] = None,
    block_size: int = 128,
    use_logn: bool = True,
    base: float = 10000.0,
):
    """同 Pack 映射、不跳块的稠密参考（PickPack 的 dense 对照，式 1 的基准）。"""
    torch = _torch()
    B, H, L, D = q.shape
    if L <= W:
        return _dense_attention(q, k, v, base)
    G = jet_long_group(L, W)
    if w is None:
        w = _default_local_window(W, block_size)
    if use_logn:
        q = _logn_scale(q, W)
    scale = 1.0 / math.sqrt(D)
    q_loc, k_loc, q_rem, k_rem = _rope_split(q, k, G, base)
    out = torch.empty_like(q)
    for qs in range(0, L, block_size):
        qe = min(qs + block_size, L)
        # 分键块累计分数，避免 L^2 全量驻留
        chunks = []
        for kss in range(0, qe, block_size):
            kee = min(kss + block_size, qe)
            local_m, causal_m = _block_masks(qs, qe, kss, kee, w)
            z_loc_pair = q_loc[:, :, qs:qe] @ k_loc[:, :, kss:kee].transpose(-1, -2)
            z_rem_pair = q_rem[:, :, qs:qe] @ k_rem[:, :, kss:kee].transpose(-1, -2)
            z = torch.where(local_m, z_loc_pair, z_rem_pair) * scale
            z = z.masked_fill(~causal_m, float("-inf"))
            chunks.append(z)
        z_full = torch.cat(chunks, dim=-1)
        p = torch.softmax(z_full, dim=-1)
        out[:, :, qs:qe] = p @ v[:, :, :qe]
    return out


# ---------------------------------------------------------------------------
# MCP stdio 服务（JSON-RPC 2.0，零额外依赖）
# ---------------------------------------------------------------------------

_TOOLS = [
    {
        "name": "pack_map_info",
        "description": "Jet-Long Pack 映射的元信息：分组数 G、映射后位移范围与式 4 有效性校验。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "L": {"type": "integer", "description": "扩展后序列长度"},
                "W": {"type": "integer", "description": "训练窗口"},
                "w": {"type": "integer", "description": "局部窗口（默认 W//2）"},
            },
            "required": ["L", "W"],
        },
    },
    {
        "name": "logn_factors",
        "description": "LogN 缩放因子 tau(i)=max(1, log(i+1)/log W)（式 11），返回采样位置列表。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "positions": {"type": "array", "items": {"type": "integer"}},
                "W": {"type": "integer"},
            },
            "required": ["positions", "W"],
        },
    },
    {
        "name": "pick_decide",
        "description": "对给定分数瓦片执行 Pick 判据（式 9-10）：输入块内行最大值与运行最大值，返回是否保留。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tile_max": {"type": "array", "items": {"type": "number"}},
                "running_max": {"type": "array", "items": {"type": "number"}},
                "lam": {"type": "number"},
            },
            "required": ["tile_max", "running_max", "lam"],
        },
    },
    {
        "name": "attention_smoke",
        "description": "小尺寸 PickPack 注意力冒烟：随机 q,k,v 走一遍映射+跳块+合并，返回输出范数与稀疏率（需 torch）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "L": {"type": "integer"},
                "W": {"type": "integer"},
                "D": {"type": "integer"},
                "lam": {"type": "number"},
                "seed": {"type": "integer"},
            },
            "required": ["L", "W"],
        },
    },
]


def _rpc_dispatch(method: str, params: dict):
    if method == "pack_map_info":
        L, W = int(params["L"]), int(params["W"])
        w = int(params.get("w", max(1, W // 2)))
        rng = jet_long_displacement_range(L, W, w)
        return {
            "G": jet_long_group(L, W),
            "displacement_range": rng,
            "valid": jet_long_valid(L, W, w),
            "in_window": L <= W,
        }
    if method == "logn_factors":
        W = int(params["W"])
        return {
            "W": W,
            "tau": [logn_factor(int(i), W) for i in params["positions"]],
        }
    if method == "pick_decide":
        keep, rm = pick_decide(
            [float(x) for x in params["tile_max"]],
            [float(x) for x in params["running_max"]],
            float(params["lam"]),
        )
        return {"keep": keep, "running_max": rm}
    if method == "attention_smoke":
        torch = _torch()
        L, W = int(params["L"]), int(params["W"])
        D = int(params.get("D", 32))
        lam = float(params.get("lam", 0.05))
        seed = int(params.get("seed", 7))
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn(1, 2, L, D, generator=gen)
        k = torch.randn(1, 2, L, D, generator=gen)
        v = torch.randn(1, 2, L, D, generator=gen)
        out, stats = pickpack_attention(q, k, v, W=W, lam=lam, return_stats=True)
        ref = dense_pack_attention(q, k, v, W=W)
        rel = (out - ref).norm() / ref.norm().clamp_min(1e-12)
        return {
            "output_norm": float(out.norm()),
            "relative_error_vs_dense": float(rel),
            **stats,
        }
    raise KeyError(method)


def serve_mcp() -> int:  # pragma: no cover
    """JSON-RPC 2.0 over stdio：initialize -> tools/list -> tools/call。"""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}), flush=True)
            continue
        rid, method = req.get("id"), req.get("method")
        if method == "initialize":
            resp = {
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "tiyao", "version": __version__},
                    "capabilities": {"tools": {}},
                },
            }
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": _TOOLS}}
        elif method == "tools/call":
            try:
                result = _rpc_dispatch(
                    req["params"]["name"], req["params"].get("arguments", {})
                )
                resp = {
                    "jsonrpc": "2.0", "id": rid,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]
                    },
                }
            except KeyError as e:
                resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"unknown tool: {e}"}}
            except Exception as e:
                resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(e)}}
        elif method == "notifications/initialized":
            continue
        else:
            resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}}
        print(json.dumps(resp, ensure_ascii=False), flush=True)
    return 0


def selftest() -> int:  # pragma: no cover
    """快速自检：映射有效性、LogN、Pick 判据、（有 torch 时）注意力冒烟。"""
    ok = jet_long_valid(4096, 1024, 128)
    r = jet_long_displacement_range(4096, 1024, 128)
    assert ok and 0 <= r["min"] and r["max"] <= 1023, "Pack validity failed"
    assert logn_factor(0, 1024) == 1.0 and logn_factor(1024, 1024) > 1.0
    keep, _ = pick_decide([0.0], [-float("inf")], 0.05)
    assert keep, "first tile must be kept"
    print(f"tiyao {__version__} selftest: pack/logn/pick OK; range={r}")
    try:
        _torch()
    except ImportError:
        print("torch 未安装：注意力路径跳过（MCP 的纯 Python 工具仍可用）")
        return 0
    torch = _torch()
    gen = torch.Generator().manual_seed(3)
    q = torch.randn(1, 1, 512, 32, generator=gen)
    k = torch.randn(1, 1, 512, 32, generator=gen)
    v = torch.randn(1, 1, 512, 32, generator=gen)
    out, stats = pickpack_attention(q, k, v, W=128, return_stats=True)
    ref = dense_pack_attention(q, k, v, W=128)
    rel = float((out - ref).norm() / ref.norm())
    print(f"attention smoke: rel_err_vs_dense={rel:.4f} sparsity={stats['sparsity']:.2f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) > 1 and sys.argv[1] == "mcp":
        sys.exit(serve_mcp())
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    print(__doc__)
    sys.exit(0)
