# fitskills

简体中文 | [English](README.en.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-16A34A.svg?style=flat-square)](LICENSE)

**机器学习 Agent Skills。**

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

也可以直接说你想把训练优化到什么程度。

```text
/fit 把当前模型训练效率提高 3 倍以上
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

### 训练效率、稳定性与收敛

| 命令 | 用途 |
|---|---|
| [`/fit-trainopt`](skills/fit-trainopt/SKILL.md) | 优化 PyTorch GPU 训练。在给定的算力和显存预算下，缩短模型达到目标效果所需的时间，让长时间训练和多阶段续训稳定运行。 |

比如，想把训练从 3 天缩短到 2 天，可以先跑一段真实训练，看看时间花在了哪里，再决定改什么。

- **每秒能训练多少数据？** 分开测数据加载、前向和反向计算、参数更新、评测和存盘的耗时。再看哪些时间可以通过调整采样和组批、混合精度、算子融合或 `torch.compile` 省下来。
- **显存够不够用？** 找出显存峰值出现在哪个批次、哪个算子。比如只有长音频会爆显存，就试试按长度动态组批，只对显存开销大的批次做激活重计算，保留短音频的大 batch。
- **训练能不能稳定跑完？** 检查长尾批次、反复编译和中断恢复。模拟一次中断，核对恢复后的采样顺序、学习率和参数更新能否接上。
- **需要多少步才能达到目标效果？** 如果训练 loss 持续下降，长音频的识别错误率却不再改善，就检查长音频实际被采到了多少、对 loss 的贡献有多大，再验证调整采样或损失权重是否有效。

每项改动单独做对照实验。最后把有效的改动合起来，用同一套独立评测集比较达到目标错误率的总用时，单独看长音频和稀有样本的结果。

[采样与组批优化示例](skills/fit-trainopt/references/sampler-and-batching.md) · [组批测试脚本](skills/fit-trainopt/templates/probe_sampler.py)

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
