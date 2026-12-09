#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提要 tiyao 测试套件。直接运行：python tests/test_tiyao.py"""

import json
import math
import subprocess
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tiyao  # noqa: E402

PASS, FAIL = [], []


def case(name):
    def deco(fn):
        def run():
            try:
                fn()
                PASS.append(name)
                print(f"  PASS {name}")
            except AssertionError as e:
                FAIL.append((name, str(e)))
                print(f"  FAIL {name}: {e}")
            except Exception as e:  # noqa: BLE001
                FAIL.append((name, f"{type(e).__name__}: {e}"))
                print(f"  ERROR {name}: {type(e).__name__}: {e}")
        run.__name__ = name
        CASES.append(run)
        return run
    return deco


CASES = []


# ---------------------------------------------------------------- 纯 Python 部分

@case("pack: 映射后位移全部落在训练窗口内（式 4）")
def _():
    for L, W, w in [(512, 128, 32), (1024, 256, 64), (4096, 1024, 128), (129, 128, 32)]:
        assert tiyao.jet_long_valid(L, W, w), f"L={L},W={W},w={w}"
        r = tiyao.jet_long_displacement_range(L, W, w)
        assert 0 <= r["min"] and r["max"] <= W - 1, f"range {r} for L={L},W={W}"


@case("pack: 局部窗口原位、窗口外按 G 分组（式 5 逐点核对）")
def _():
    L, W, w = 512, 128, 32
    G = tiyao.jet_long_group(L, W)
    assert G == 4
    # 局部对：i-j<w → 位移 i-j
    assert tiyao.jet_long_displacement(100, 90, W, w, G) == 10
    # 窗口外：位移 floor(i/G)-floor(j/G)
    assert tiyao.jet_long_displacement(500, 0, W, w, G) == 125 - 0
    assert tiyao.jet_long_displacement(500, 100, W, w, G) == 125 - 25


@case("pack: L<=W 时恒等（G=1，全部原位）")
def _():
    assert tiyao.jet_long_group(100, 128) == 1
    assert tiyao.jet_long_valid(100, 128, 32)
    r = tiyao.jet_long_displacement_range(100, 128, 32)
    assert r["max"] <= 99 and r["min"] >= 0


@case("logn: 窗口内 tau=1，窗口外单调增（式 11）")
def _():
    W = 256
    for i in range(W):
        assert tiyao.logn_factor(i, W) == 1.0, f"tau({i}) != 1"
    assert tiyao.logn_factor(W, W) == math.log(W + 1) / math.log(W) > 1.0
    taus = [tiyao.logn_factor(i, W) for i in range(W, 4 * W)]
    assert all(b >= a for a, b in zip(taus, taus[1:]))


@case("pick: 首块必保留；判据与式 9 一致；状态更新只发生在保留块（式 10）")
def _():
    neg_inf = -float("inf")
    keep, rm = tiyao.pick_decide([0.5], [neg_inf], 0.05)
    assert keep and rm == [0.5]
    # gap = 0.5 - 0.5 = 0 >= log(0.05) ≈ -3.0 → 保留
    keep, rm = tiyao.pick_decide([0.5], [0.5], 0.05)
    assert keep and rm == [0.5]
    # gap = -10 < log(lam) → 跳过，运行最大值不变
    keep, rm = tiyao.pick_decide([-10.0], [0.5], 0.05)
    assert not keep and rm == [0.5]
    # 多行取 max
    keep, _ = tiyao.pick_decide([-10.0, 0.0], [0.5, -5.0], 0.05)
    assert keep  # 第二行 gap=5 >= log(0.05)


# ---------------------------------------------------------------- torch 部分

def _need_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


TORCH = _need_torch()
if TORCH:
    import torch

    def _mk(L, D=32, H=2, B=1, seed=7):
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(B, H, L, D, generator=g)
        k = torch.randn(B, H, L, D, generator=g)
        v = torch.randn(B, H, L, D, generator=g)
        return q, k, v

    @case("rope: 等价性 rope(q,a)·rope(k,b) == rope(q,a-b)·k（分数只依赖位移）")
    def _():
        torch.manual_seed(1)
        q = torch.randn(1, 1, 8, 16)
        k = torch.randn(1, 1, 8, 16)
        for a in range(8):
            for b in range(8):
                s1 = (tiyao.rope_apply(q, torch.tensor([a])) @ tiyao.rope_apply(k, torch.tensor([b])).transpose(-1, -2))
                s2 = tiyao.rope_apply(q, torch.tensor([a - b])) @ k.transpose(-1, -2)
                assert torch.allclose(s1, s2, atol=1e-5), f"({a},{b}) {s1} vs {s2}"

    @case("rope: 同位置分数等于未旋转点积")
    def _():
        torch.manual_seed(2)
        q = torch.randn(1, 1, 4, 16)
        k = torch.randn(1, 1, 4, 16)
        p = torch.zeros(4, dtype=torch.long)
        s = tiyao.rope_apply(q, p) @ tiyao.rope_apply(k, p).transpose(-1, -2)
        assert torch.allclose(s, q @ k.transpose(-1, -2), atol=1e-5)

    @case("logn: 窗口内序列 use_logn 开关不改变输出")
    def _():
        q, k, v = _mk(128, seed=5)
        o1 = tiyao.pickpack_attention(q, k, v, W=256, use_logn=True)
        o2 = tiyao.pickpack_attention(q, k, v, W=256, use_logn=False)
        assert torch.allclose(o1, o2, atol=1e-6)

    @case("logn: L<=W 时与原生稠密注意力一致（恒等映射）")
    def _():
        q, k, v = _mk(100, seed=11)
        o = tiyao.pickpack_attention(q, k, v, W=128)
        r = tiyao.dense_pack_attention(q, k, v, W=128)
        assert torch.allclose(o, r, atol=1e-5)

    @case("pick: 稀疏率随 lam 单调；统计口径正确")
    def _():
        q, k, v = _mk(1024, seed=13)
        sp = []
        for lam in (0.01, 0.1, 0.5):
            _, st = tiyao.pickpack_attention(q, k, v, W=256, lam=lam, return_stats=True)
            sp.append(st["sparsity"])
        assert sp[0] >= sp[1] >= sp[2], f"sparsity not monotone: {sp}"
        assert 0.0 <= sp[0] <= 1.0

    @case("pick: 首个远程块必保留；lam→0 退化为稠密（贪心在线规则核对）")
    def _():
        # 用公开 API 重算某查询块的远程块分数，核对在线贪心首块保留
        torch.manual_seed(3)
        L, W, w, bs = 512, 128, 8, 32
        q, k, v = _mk(L, seed=3)
        out, stats = tiyao.pickpack_attention(q, k, v, W=W, w=w, block_size=bs, lam=0.3, return_stats=True)
        assert stats["kept_tiles"] >= 1 and stats["remote_tiles"] >= stats["kept_tiles"]
        assert 0.0 <= stats["sparsity"] <= 1.0
        # 查询块 1（qs=bs）的远程键块 [0, ls) 存在且首块必保留
        G = tiyao.jet_long_group(L, W)
        qs, ls = bs, bs - w + 1
        assert ls > 0, "测试前提：查询块 1 须有远程键块"
        q_loc = tiyao.rope_apply(q, torch.arange(L))
        k_rem = tiyao.rope_apply(k, torch.arange(L) // G)
        z = q_loc[:, :, qs:qs + bs] @ k_rem[:, :, :ls].transpose(-1, -2) / math.sqrt(q.shape[-1])
        m = z.amax(dim=-1)[0, 0]  # (bq,)
        keep1, _ = tiyao.pick_decide(m.tolist(), [-float("inf")] * m.numel(), 0.3)
        assert keep1, "first remote tile must be kept"
        # lam→0：全部远程块保留，输出逼近同映射稠密参考
        ref = tiyao.dense_pack_attention(q, k, v, W=W, w=w, block_size=bs)
        out_all, st_all = tiyao.pickpack_attention(q, k, v, W=W, w=w, block_size=bs, lam=1e-30, return_stats=True)
        assert st_all["sparsity"] == 0.0, f"lam→0 应全保留，got {st_all['sparsity']}"
        rel = float((out_all - ref).norm() / ref.norm())
        assert rel < 1e-4, f"全保留时应与稠密一致，rel={rel}"
        assert torch.isfinite(out).all()

    @case("端到端: PickPack vs 同映射稠密参考，相对误差有界且随稀疏率记录")
    def _():
        q, k, v = _mk(1024, D=32, seed=17)
        ref = tiyao.dense_pack_attention(q, k, v, W=256)
        out, st = tiyao.pickpack_attention(q, k, v, W=256, lam=0.5, return_stats=True)
        rel = float((out - ref).norm() / ref.norm())
        assert rel < 0.5, f"rel err {rel} too large at lam=0.5 (sparsity {st['sparsity']:.2f})"
        print(f"    [rel_err={rel:.4f} sparsity={st['sparsity']:.2f}]")

    @case("端到端: mini transformer 冒烟（随机权重，长序列可前向）")
    def _():
        torch.manual_seed(23)
        D, H, L, W = 32, 2, 2048, 512
        q, k, v = _mk(L, D=D, H=H, seed=23)
        o, st = tiyao.pickpack_attention(q, k, v, W=W, lam=0.2, return_stats=True)
        assert o.shape == q.shape and torch.isfinite(o).all()
        print(f"    [L={L} W={W} sparsity={st['sparsity']:.2f}]")

    @case("红蓝: 全零分数无 NaN，输出为均匀注意力的期望")
    def _():
        L, W, D, H = 512, 128, 16, 1
        q = torch.zeros(1, H, L, D)
        k = torch.zeros(1, H, L, D)
        v = torch.randn(1, H, L, D, generator=torch.Generator().manual_seed(9))
        out, st = tiyao.pickpack_attention(q, k, v, W=W, return_stats=True)
        assert torch.isfinite(out).all()
        # 全零分数 → softmax 均匀 → 输出 = 因果键的均值
        i = torch.arange(L)[:, None]
        j = torch.arange(L)[None, :]
        mask = (j <= i).float()[None, None]
        expect = (mask @ v) / mask.sum(-1, keepdim=True)
        assert torch.allclose(out, expect, atol=1e-4), f"{out[0,0,1]} vs {expect[0,0,1]}"

    @case("红蓝: 极端分数（±1e4）数值稳定")
    def _():
        torch.manual_seed(31)
        q, k, v = _mk(512, seed=31)
        q = q * 100.0  # 分数量级 ~1e4
        out = tiyao.pickpack_attention(q, k, v, W=128)
        assert torch.isfinite(out).all()

    @case("红蓝: 窗口边界 L=W 与 L=W+1")
    def _():
        q, k, v = _mk(128, seed=41)
        o_w = tiyao.pickpack_attention(q, k, v, W=128)
        r_w = tiyao.dense_pack_attention(q, k, v, W=128)
        assert torch.allclose(o_w, r_w, atol=1e-5)
        q, k, v = _mk(129, seed=42)
        o1 = tiyao.pickpack_attention(q, k, v, W=128, return_stats=False)
        r1 = tiyao.dense_pack_attention(q, k, v, W=128)
        assert o1.shape == r1.shape and torch.isfinite(o1).all()
        # G=2：tau 在 i>=W 处 >1
        assert tiyao.jet_long_group(129, 128) == 2

    @case("红蓝: 可跳块场景（后段键置零）稀疏率高且误差可控")
    def _():
        # 远程键置零后，其块行最大为 0，与运行最大差 < log λ → 在线判据应跳过
        g = torch.Generator().manual_seed(11)
        L, W, D, H = 4096, 1024, 64, 4
        q = torch.randn(1, H, L, D, generator=g)
        k = torch.randn(1, H, L, D, generator=g) * 3.0
        v = torch.randn(1, H, L, D, generator=g)
        k[:, :, 512:, :] = 0.0
        out, st = tiyao.pickpack_attention(q, k, v, W=W, lam=0.05, return_stats=True)
        assert st["sparsity"] > 0.3, f"应出现明显跳块, sparsity={st['sparsity']}"
        ref = tiyao.dense_pack_attention(q, k, v, W=W)
        rel = float((out - ref).norm() / ref.norm())
        assert rel < 0.2, f"跳块后误差应可控, rel={rel}"
        print(f"    [sparsity={st['sparsity']:.2f} rel={rel:.4f}]")

    @case("资源: 内存峰值与耗时冒烟（对照口径记录，不虚报）")
    def _():
        import time
        import tracemalloc
        q, k, v = _mk(4096, D=64, H=4, seed=51)
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = tiyao.dense_pack_attention(q, k, v, W=1024)
        t_dense = time.perf_counter() - t0
        _, peak_dense = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        out, st = tiyao.pickpack_attention(q, k, v, W=1024, lam=0.3, return_stats=True)
        t_pick = time.perf_counter() - t0
        _, peak_pick = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"    [dense: {t_dense:.2f}s peak={peak_dense/1e6:.1f}MB | "
              f"pick: {t_pick:.2f}s peak={peak_pick/1e6:.1f}MB sparsity={st['sparsity']:.2f}]")


# ---------------------------------------------------------------- MCP 握手

@case("mcp: initialize → tools/list → tools/call 握手与调用")
def _():
    here = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    p = subprocess.Popen(
        [sys.executable, str(here / "tiyao.py"), "mcp"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True,
    )
    try:
        req = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test"}}}
        p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush()
        resp = json.loads(p.stdout.readline())
        assert resp["result"]["serverInfo"]["name"] == "tiyao"
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n"); p.stdin.flush()
        resp = json.loads(p.stdout.readline())
        names = [t["name"] for t in resp["result"]["tools"]]
        assert "pack_map_info" in names and "pick_decide" in names
        call = {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "pack_map_info", "arguments": {"L": 4096, "W": 1024}}}
        p.stdin.write(json.dumps(call) + "\n"); p.stdin.flush()
        resp = json.loads(p.stdout.readline())
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert payload["valid"] and payload["G"] == 4
        # pick_decide 纯 Python 工具
        call = {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "pick_decide", "arguments": {"tile_max": [1.0], "running_max": [0.0], "lam": 0.5}}}
        p.stdin.write(json.dumps(call) + "\n"); p.stdin.flush()
        resp = json.loads(p.stdout.readline())
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert payload["keep"] is True
    finally:
        p.stdin.close(); p.wait(timeout=10)


def main():
    print(f"tiyao tests (torch={'yes' if TORCH else 'no'})")
    for c in CASES:
        c()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for n, e in FAIL:
            print(f"  FAILED: {n}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
