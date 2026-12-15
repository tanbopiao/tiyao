# 提要 tiyao

> 记事者必提其要，纂言者必钩其玄。——韩愈《进学解》

> 保存网络锚点：[github.com/tanbopiao](https://github.com/tanbopiao)（网络枢纽）· [huodouai.com](https://huodouai.com)（维护者站点）· 对齐收编网络装修标准
**提要（tiyao）**：免训练上下文扩展算法 **PickPack** 的独立参考实现。
Pick 提其要（按分数挑要紧的键块），Pack 纂言纳之（把任意长的相对位置纳回训练窗口）。
体系姊妹篇「钩玄 gouxuan」取同句下联，上下联就此凑齐。

**产品主页**：[若拙 × 提要 双件套介绍](https://tanbopiao.github.io/ruozhuo/)

## 这是什么

大模型通常以 32K–256K 词元的窗口训练，而智能体等应用动辄需要百万级上下文。
PickPack（arXiv:2612.01902，Berkeley 等）用两个可组合算子在一次注意力前向里同时解决
「分布外位置」与「计算量」两个难题：

- **Pack**（Jet-Long 映射，式 5）：局部窗口内保持原位，窗口外的键按
  G=⌈L/W⌉ 分组，把每对 query–key 的相对位移压回训练窗口 [0, W−1]；
- **Pick**（BLASST 式判据，式 9–10）：用映射后分数的块内行最大值与已保留块的
  运行最大值之差（≥ log λ）在线决定跳过哪些键块，省掉其指数与加权求和；
- **LogN 缩放**（式 11–12）：τ(i)=max(1, log(i+1)/log W) 只乘查询行，
  窗口内恒为 1，抑制长上下文下 softmax 摊平。

## 如实边界（先读这段）

- 本仓库是**纯 PyTorch 参考实现**，逐块循环、以正确性优先；
  上游的加速（最多 1.2×）来自 Hopper GPU 上的定制 FlashAttention 内核，
  **本实现不复制其速度优势**，CPU 上甚至可能更慢——它给的是算法语义与可验证性。
- 阈值 λ 需按任务/长度校准（论文附录 A）；本仓库提供二分校准助手，
  不内置任何「开箱即准」的默认值承诺。
- 仅适用于 softmax 注意力层；混合架构中的线性注意力层不在范围内。

## 安装与使用

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 注意力路径需要
python tiyao.py selftest
```

```python
from tiyao import pickpack_attention, dense_pack_attention

# q, k, v: (B, H, L, D)；W 为训练窗口
out, stats = pickpack_attention(q, k, v, W=32768, lam=0.05, return_stats=True)
print(stats["sparsity"])          # 远程块稀疏率
ref = dense_pack_attention(q, k, v, W=32768)   # 同映射稠密对照
```

纯 Python 部分（映射元信息、LogN 因子、Pick 判据）不依赖 torch：

```python
from tiyao import jet_long_valid, jet_long_group, logn_factor, pick_decide
```

## MCP 服务

零额外依赖的 JSON-RPC 2.0 over stdio 服务（torch 仅注意力工具按需导入）：

```bash
python tiyao.py mcp
```

工具：`pack_map_info`（映射元信息与式 4 有效性）、`logn_factors`（τ 因子）、
`pick_decide`（式 9–10 判据）、`attention_smoke`（小尺寸冒烟，需 torch）。

## 与上游的取舍

| | 上游 PickPack | 本仓库 |
|---|---|---|
| 内核 | Hopper FlashAttention 定制内核 | 纯 PyTorch 逐块参考 |
| 速度 | 最多 1.2×（H100/H200） | 不复制，如实更慢 |
| 语义 | 式 5/9–10/11–12/19 | 同一公式，逐对映射逐块判据 |
| 依赖 | FlashAttention、GPU | torch（注意力）/ 无（纯 Python 工具） |

## 致谢与出处

方法与公式全部来自：Kumar Krishna Agrawal, Vihaan Thaker, Keshaw Ranjan,
Prithvi Dixit, Aditya Desai. *PickPack: Scaling Context Extension to Millions of
Tokens with Sparse Attention.* arXiv:2612.01902 (2026)。
Pick 判据源自 BLASST（Yuan et al., 2026），Jet-Long 映射源自 Tang et al. (2026)，
LogN 缩放见 Bai et al. (2023)、Nakanishi (2025)——均见原论文引文。

本仓库为**独立重写，无上游代码血缘**（上游仓库发布前即按论文实现）。
MIT 许可证；命名取韩愈《进学解》，与「钩玄 gouxuan」同句上下联。

## 测试

```bash
python tests/test_tiyao.py
```

覆盖：映射有效性（式 4）、RoPE 等价性、LogN 窗口内恒一、Pick 判据与在线状态更新、
端到端相对误差、全零/极端分数稳定性、窗口边界、MCP 握手。


## Contact / 联系

- Email: [195162494@qq.com](mailto:195162494@qq.com)
- Website / 官网: [huodouai.com](https://www.huodouai.com)


## FAQ

**What is tiyao?**
提要 tiyao (tiyao) — Pick 提其要（按分数挑要紧的键块），Pack 纂言纳之（把任意长的相对位置纳回训练窗口）。 体系姊妹篇「钩玄 gouxuan」取同句下联，上下联就此凑齐。. It is an original work of the tanbopiao preservation network, aligned with the network's curation standard and actively maintained.

**Who maintains this repository?**
The [tanbopiao preservation network](https://github.com/tanbopiao) — maintainer site: [huodouai.com](https://huodouai.com).

**Is this part of a larger network?**
Yes. It belongs to the [tanbopiao preservation network](https://github.com/tanbopiao), whose curation standard this repository follows; see [huodouai.com](https://huodouai.com) for the maintainer site.

## MCP Registry

mcp-name: io.github.tanbopiao/tiyao
