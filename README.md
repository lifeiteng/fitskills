# fitskills

简体中文 | [English](README.en.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-16A34A.svg?style=flat-square)](LICENSE)

**来自机器学习一线的 Agent Skills。**

同一个模型换了推理引擎，输出对不上；训练遇到长序列，显存偶尔不够用。在 Claude Code、Codex 等支持 Skills 的 Agent 里，输入 `/fit`，说说你遇到的问题。

## 快速开始

**第 1 步：安装**

```bash
npx -y skills add lifeiteng/fitskills -g --all
```

在 Claude Code 里也可以通过插件市场安装：

```
/plugin marketplace add lifeiteng/fitskills
/plugin install fitskills@fitskills
```

**第 2 步：把问题交给 `/fit`**

在 Agent 的对话框里输入 `/fit`，后面写上你的情况。信息不完整也没关系，它会追问：

```text
/fit 我们把 MoE 模型从 vLLM 迁到自研引擎，greedy 解码第 300 个 token 起输出不一样了，logits 差在 1e-3 量级。先查哪里？
```

训练时遇到问题，也可以这样问。

```text
/fit 用 PyTorch 训练时，短序列跑得好好的，长序列偶尔爆显存。能不能保留短序列的 batch size？
```

**第 3 步：在同一个对话里继续**

拿到结果后，直接补充数据或导出的张量，不用重新输入命令。

## 全部 Skill

### 入口

| 命令 | 用途 |
|---|---|
| [`/fit`](skills/fit/SKILL.md) | 根据你的问题选择技能，并安排先后顺序 |

### 数值与精度

| 命令 | 用途 |
|---|---|
| [`/fit-bitexact`](skills/fit-bitexact/SKILL.md) | 让同一个大模型在两套实现之间逐位算出相同结果。两套实现可以是不同 GPU、不同推理引擎，也可以是推理和训练。按依赖顺序推进：核对输入 → 第 0 层逐算子 → decode → 逐层 → 长记录 → 回收速度。附按位比较、导出与回放钩子、GEMM 探针三个模板 |

`fit-bitexact` 实战：DeepSeek V4.1 对齐 NVIDIA GPU 与 Mac Studio（Apple M5 Ultra）上的推理过程，与参考实现对比，4 条完整记录、共 23 亿个数，0 位不同；修复后 prefill 反而快了约 2%。完整过程见[公众号文章](https://mp.weixin.qq.com/s/9Fvh3UuxGfa8xDVZ1rQEag)。

### 训练优化与稳定性

| 命令 | 用途 |
|---|---|
| [`/fit-trainopt`](skills/fit-trainopt/SKILL.md) | 排查 PyTorch GPU 训练慢、显存不足、`torch.compile` 反复编译、断点续训失败或验证指标停滞等问题。用对照实验验证每项改动。 |

以长序列偶尔爆显存为例，先按批次形状比较峰值显存。如果发现长序列的显存主要花在保存激活上，就试试只对较大的批次做激活重计算。用两版都能跑的批次交替测试（AB/BA），比较吞吐，核对损失和梯度。最后单独用长序列压测，记录峰值显存。

[采样与组批优化](skills/fit-trainopt/references/sampler-and-batching.md)介绍如何按长度分桶、动态组批。固定每次参数更新用到的样本，比较每秒处理的有效帧数或 token 数，再检查收敛速度和长序列、稀有样本上的效果。[查看组批模板](skills/fit-trainopt/templates/probe_sampler.py)

**实测案例**

单张 RTX PRO 6000（96 GB），多任务模型共 4.82 亿参数，其中 984 万参与训练。经过多项优化，单次评测从 483 秒缩短到约 120 秒。叶子模块输出的浮点元素中，FP32 占比从 27.8% 降到 16.1%。

[训练优化指南](skills/fit-trainopt/SKILL.md) · [6 个 Python 模板](skills/fit-trainopt/templates/)

## 路线图

下面这些技能整理中，还没有发布：

| 方向 | 计划内容 |
|---|---|
| MoE 量化与剪枝 | `TODO` |


## 关于作者

Feiteng Li · X：[@FeitengLi](https://x.com/FeitengLi)

公众号：Generative AI

<img src="assets/wechat-qr.png" alt="公众号二维码" width="480">

## 目录结构

```
skills/
├── fit/                    # 入口与调度
├── fit-bitexact/
│   ├── SKILL.md            # 推进路线、比较判据、交接约定
│   ├── references/         # 目标侧修法、参考侧建模、根因速查
│   └── templates/          # compare.py、dump_hooks.py、probe_gemm.py
└── fit-trainopt/
    ├── SKILL.md            # S0–S7 推进路线、分诊表、验收契约
    ├── references/         # 采样与组批、精度与动态编译、显存与数据加载、优化器与 CUDA Graph、收敛诊断与续训、根因速查
    └── templates/          # bench_ab.py、probe_sampler.py、audit_bf16.py、probe_compile.py、probe_memory.py、probe_continuation.py
```

## 许可证

[MIT](LICENSE)。可以自由使用、修改和再发布，保留版权声明即可。
