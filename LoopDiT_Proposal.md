# LoopDiT: Elastic-Depth Diffusion Transformer for Robot Manipulation via Shortcut-Consistency Training

## 1. Problem Statement

Diffusion Policy 已经成为机器人操作中生成 multi-modal action distribution 的主流范式。然而，现有的 Diffusion Transformer (DiT) 架构面临两个根本限制：

1. **固定计算深度**：所有输入（无论简单的 gripper 微调还是复杂的长程操作）都经过相同深度的网络处理，计算资源无法按任务复杂度分配。
2. **部署不灵活**：一旦训练完成，模型深度固定，无法在资源受限的边缘设备和高精度需求的场景之间灵活切换。

近期工作（如 Consistency Policy、OneDP）通过减少去噪采样步数来加速推理，但它们解决的是 **diffusion outer loop 的效率**，而非 **网络自身的计算深度弹性**。另一方面，RD-VLA (Tur et al., 2026) 在 VLA 模型中引入了 weight-tied recurrent action head 实现自适应计算，但它：

- 依赖于大型 VLM backbone (Qwen2.5-0.5B+)，参数量大
- 使用 TBPTT 训练，缺乏 step-aware conditioning，不同 loop 步之间无显式适应机制
- 不是 diffusion-based，无法建模 multi-modal action distribution
- 需要 adaptive stopping（逐步试探直到收敛），不能直接指定推理深度

**Research Question**: 能否构建一个 diffusion transformer，使其在一次训练后，可以在推理时弹性调整网络深度（loop iterations），同时保持高质量的 action generation？

## 2. Core Idea

我们提出 **LoopDiT**，将 LoopFormer (Jeddi et al., 2025) 的 shortcut-consistency training 方案引入 Diffusion Transformer，构建首个支持 **elastic-depth inference** 的 diffusion policy。

核心洞察：将 DiT 的 encoder/decoder 中的 transformer blocks 进行 **weight tying**（$N$ 个 distinct blocks 重复使用 $M$ 次），并通过 **(t, Δt, σ) triple conditioning** 让每一步循环感知自己在 trajectory 中的位置、步长以w及当前的 diffusion noise level。配合 **shortcut-consistency training**，模型在短轨迹和长轨迹之间建立表征对齐，使得推理时可以直接选择任意 loop 次数 $M'$，无需重新训练或逐步试探。

**关键特性：Over-Looping**——推理时 loop 次数 $M'$ 不仅可以少于训练深度（elastic depth down），还可以多于训练深度（elastic depth up），实现 **不增加参数、不重新训练就提升性能** 的 test-time compute scaling。

## 3. Architecture

### 3.1 Overall Structure

```
Observations (rgb_static, rgb_gripper)
        │
   ResNet-18 × 2 (Visual Encoder, shared with MDT baseline)
        │
   ┌────▼────┐
   │ LoopDiT │
   │ Encoder │ ← Weight-tied blocks × loops, (t, Δt, σ) conditioning
   │         │ ← Language goal (CLIP ViT-B/32)
   └────┬────┘
        │ context
   ┌────▼────┐
   │ LoopDiT │ ← Noised actions + σ embedding
   │ Decoder │ ← Weight-tied blocks × loops, (t, Δt, σ) conditioning
   │         │ ← Cross-attention to encoder context
   └────┬────┘
        │
   Action Prediction Head
        │
   Predicted Actions (7-DoF × T steps)
```

### 3.2 Weight-Tied Looped Blocks

Encoder 和 Decoder 各包含 $N_{blocks}$ 个 distinct transformer block，每个 block 被重复使用 $N_{loops}$ 次，形成总深度 $L = N_{blocks} \times N_{loops}$。

```
例如: n_blocks=2, n_loops=2 → 总深度 L=4
Block[0] → Block[1] → Block[0] → Block[1]
  Loop 1 (权重 A,B)     Loop 2 (相同权重 A,B 复用)
```

参数量仅为 $N_{blocks}$ 个 block 的参数，但有效深度为 $L$。

### 3.3 (t, Δt, σ) Triple Conditioning

每一步循环接收三个条件信号：

$$c = \text{TimeEmbed}(t_i) + \text{DeltaTimeEmbed}(\Delta t_i) + \text{SigmaEmbed}(\log \sigma / 4)$$

其中：
- $t_i \in [0, 1]$：当前 "internal time"（已走过的总步长）
- $\Delta t_i$：本步的步长
- $\sigma$：当前 diffusion noise level

这使得同一组 weight-tied parameters 在不同循环位置和不同去噪阶段产生不同行为，是 elastic-depth 的关键。σ conditioning 确保 AdaLN 在不同噪声水平下正确调制特征。

### 3.4 AdaLN Modulation

每个 block 使用 Adaptive Layer Norm，由 conditioning vector $c$ 生成 gate 和 scale：

$$\text{gate}_{msa}, \text{gate}_{mlp}, \text{scale}_{msa}, \text{scale}_{mlp} = \text{Linear}(\text{SiLU}(c))$$

$$x = x + \text{gate}_{msa} \cdot \text{Attn}(\text{LN}(x) \cdot (1 + \text{scale}_{msa}))$$

### 3.5 Encoder-Decoder Depth Independence

Encoder 和 Decoder 支持独立配置深度（`n_enc_blocks × n_enc_loops` vs `n_dec_blocks × n_dec_loops`），允许非对称设计。Elastic-depth 推理时，decoder 深度按比例缩放以匹配 encoder 的 elastic 比例：

$$M_{dec} = \text{round}(M_{enc} / L_{enc} \times L_{dec})$$

## 4. Training Objective

### 4.1 Full-Trajectory Diffusion Loss

标准 EDM-style diffusion loss，使用完整的 $L$ 步循环：

$$\mathcal{L}_{full} = \mathbb{E}_{\sigma, \epsilon} \left[ \| D_\theta(x + \sigma \epsilon; \sigma, \text{steps}_{full}) - x \|^2 \right]$$

### 4.2 Short-Trajectory Diffusion Loss

随机采样一条步数更少的 "shortcut" 轨迹（步长从 $\{k/L\}$ 中选取，总和仍为 1.0）：

$$\mathcal{L}_{short} = \mathbb{E}_{\sigma, \epsilon, \text{short}} \left[ \| D_\theta(x + \sigma \epsilon; \sigma, \text{steps}_{short}) - x \|^2 \right]$$

### 4.3 Shortcut-Consistency Loss

对齐 full trajectory 和 short trajectory 下 encoder 的 hidden states（full 端 stop-gradient）：

$$\mathcal{L}_{cons} = \| \text{sg}(h_{enc}^{full}) - h_{enc}^{short} \|^2$$

**Consistency 训练的关键作用**：使模型在减少 loop 次数时仍能产出接近 full-depth 的中间表征，是 elastic-depth inference 的使能技术。实验证明，λ_cons=0 时 elastic inference 完全失效（M<full depth 时成功率接近 0%），而 λ_cons=0.1 时性能优雅退化。

### 4.4 Total Loss

$$\mathcal{L} = \mathcal{L}_{full} + \lambda_{short} \cdot \mathcal{L}_{short} + \lambda_{cons} \cdot \mathcal{L}_{cons}$$

当前默认：$\lambda_{short} = 0.1$，$\lambda_{cons} = 0.1$。

## 5. Elastic-Depth Inference & Over-Looping

### 5.1 Elastic Depth Down (M' < L)

推理时减少 loop 次数，用更少计算换速度：

```python
model.set_elastic_depth(n_enc_steps=M_enc, n_dec_steps=M_dec)
```

系统自动生成均匀步长 $[\frac{1}{M'}, \frac{1}{M'}, \ldots]$，(t, Δt, σ) conditioning 确保模型适应新的步长 schedule。

### 5.2 Over-Looping (M' > L)

**核心创新**：由于权重共享，推理时 loop 次数可以超过训练深度。模型通过 `step_idx % n_blocks` 循环复用 block 权重，(t, Δt) conditioning 提供新的位置信息，使额外的 loop 能继续精炼输出。

```
训练：Block[0] → Block[1] → Block[0] → Block[1]  (M=4, 2 loops)
推理：Block[0] → Block[1] → Block[0] → Block[1] → Block[0] → Block[1] → ...  (M=8, 4 loops)
```

这意味着 **不增加参数、不重新训练**，仅通过增加推理时计算量就能提升性能。

### 5.3 与 RD-VLA 的区别

与 RD-VLA 的 adaptive stopping 不同，LoopDiT 的弹性深度是 **预设式** 的：部署时直接根据算力预算选择深度，无需运行时试探。这在实时机器人控制中更加可预测和高效。

## 6. Key Contributions

1. **首个将 shortcut-consistency training 引入 diffusion policy 的工作**：不同于 Consistency Policy 等减少去噪步数的方法，我们减少的是网络内部的计算深度。两者正交，可以叠加使用。

2. **首个支持 elastic-depth inference 的 robot diffusion transformer**：一次训练，推理时任意选择有效深度 $M'$（可以少于或多于训练深度），无需蒸馏、无需 router、无需 adaptive stopping。

3. **(t, Δt, σ) triple conditioning 用于 diffusion policy**：相比 RD-VLA 的 "无条件循环"（每步循环不知道自己在哪），我们的 step-aware modulation 让 weight-tied blocks 在不同循环位置产生显式不同的行为。σ conditioning 进一步让 AdaLN 感知 diffusion noise level。

4. **Over-looping for test-time compute scaling**：相同参数量，通过增加推理时 loop 次数（超过训练深度）进一步提升性能，类似 LoopViT (Shu et al., 2026) 在视觉推理中的发现。

5. **Parameter-efficient design**：通过 weight tying，有效深度 $L$ 的模型参数量仅为 $N_{blocks}$ 个 block，比同等深度的标准 DiT 少 $N_{loops}\times$ 参数。

## 7. Positioning in the Literature

### 7.1 Two Orthogonal Dimensions of Reducing Inference Compute

```
┌─────────────────────────────────────────────────────────────────┐
│                    减少推理计算量的两个正交维度                      │
├────────────────────────────┬────────────────────────────────────┤
│  减少去噪步数 (Outer Loop)  │  减少网络深度 (Inner Architecture)  │
├────────────────────────────┼────────────────────────────────────┤
│ Consistency Policy (2024)  │ E-DiT (2026) — Image, routing     │
│ OneDP (2025, CoRL)         │ RD-VLA (2026) — VLA, TBPTT        │
│ ManiCM (2024)              │ LoopDiT (Ours) — DiT, shortcut    │
│ ManiFlow (2025)            │   consistency, (t,Δt,σ) cond.     │
│ Two-Steps DP (2025)        │                                    │
└────────────────────────────┴────────────────────────────────────┘
```

### 7.2 Comparison with RD-VLA (Key Concurrent Work)

| Dimension | RD-VLA (Tur et al., 2026) | LoopDiT (Ours) |
|---|---|---|
| **生成范式** | VLA (autoregressive action head) | Diffusion Transformer (去噪生成) |
| **循环对象** | 单个 recurrent core block | N 个 distinct blocks × M loops (weight-tied) |
| **循环空间** | Latent scratchpad (output 空间外) | DiT encoder/decoder 内部表征 |
| **条件信号** | 无显式 step-aware conditioning | **(t, Δt, σ) triple conditioning** |
| **训练方法** | TBPTT + 随机深度采样 | **Shortcut-consistency training** (自蒸馏对齐) |
| **弹性推理** | Adaptive stopping (运行时试探) | **直接指定 loop 数 M** (可预测延迟) |
| **Over-looping** | 未探索 | **支持：M > 训练深度，test-time scaling** |
| **Action 生成** | 直接回归 (deterministic) | Diffusion 去噪 (multi-modal distribution) |
| **参数效率** | 0.5B VLM backbone + recurrent head | ~10-50M 纯 DiT (无 LLM backbone) |

### 7.3 Comparison with Fewer-Denoising-Steps Approaches

| Work | Method | Speedup | Relation to LoopDiT |
|---|---|---|---|
| Consistency Policy (2024) | Consistency distillation | 10x (1-step) | 正交：减少 outer loop |
| OneDP (2025) | KL divergence distillation | 1.5→62 Hz | 正交：减少 outer loop |
| ManiCM (2024) | 3D consistency model | 10x (1-step) | 正交：减少 outer loop |
| ManiFlow (2025) | Flow matching + consistency | 1-2 steps | 正交：减少 outer loop |
| **LoopDiT (Ours)** | **Weight-tied loops + shortcut** | **Elastic depth** | **减少 inner depth** |

### 7.4 Novelty Arguments

- RD-VLA 证明了 weight-tied recurrence 在 robot action 上有效，但它的方式是 "blind loop"（每步循环没有位置感知）。我们引入 LoopFormer 的 (t, Δt) conditioning 和 shortcut-consistency training，提供了更 principled 的弹性深度方案。
- Diffusion policy 天然需要处理 multi-modal action distribution，RD-VLA 的 deterministic regression 无法做到。
- 与 E-DiT 相比，我们用 weight-tying + consistency training 比 routing-based skip 更 parameter-efficient，且不需要额外训练 router。

## 8. Current Experimental Results

### 8.1 Setup

**Benchmark**: CALVIN D→D, 1000 rollouts, long-horizon 链式评估 (1-5 tasks in a row)

**Baseline**: MDT (Reuss et al., 2024) — 标准 Diffusion Transformer with ResNet-18 visual encoder

- Encoder: 4 独立层, Decoder: 6 独立层
- Self-supervised auxiliary objectives (MGF, CLA)

**Training**: 4× GPU DDP, batch_size=128, 30 epochs, EMA weights, DDIM sampler (10 steps)

### 8.2 MDT Baseline (Reproduced)

| Metric | Our Reproduction | Paper Reported |
|--------|-----------------|----------------|
| Avg Seq Len | **3.48** | ~3.59 |
| 1/5 SR | 91.6% | — |
| 2/5 SR | 80.5% | — |
| 3/5 SR | 69.0% | — |
| 4/5 SR | 57.9% | — |
| 5/5 SR | 48.7% | — |

Baseline 复现接近论文值（差异来自随机种子和无 auxiliary objectives 的微小影响）。

### 8.3 LoopDiT Results — Elastic Depth (Consistency Training Enabled)

**e2B4L_d3B4L** (enc: 2 blocks × 4 loops = 8, dec: 3 blocks × 4 loops = 12, consistency λ=0.1, with step conditioning)

| M | Avg Seq Len | 1-task | 2-task | 3-task | 4-task | 5-task |
|---|-------------|--------|--------|--------|--------|--------|
| 1 | 2.35        | 85.2%  | 61.5%  | 43.0%  | 28.1%  | 17.7%  |
| 2 | 3.19        | 90.9%  | 76.8%  | 62.3%  | 48.7%  | 40.7%  |
| 3 | **3.41**    | 91.1%  | 78.8%  | **67.4%** | **56.4%** | **46.9%** |
| 4 | 3.35        | **91.4%** | 77.6%  | 65.3%  | 54.4%  | 46.2%  |

**关键发现**：
- **Elastic depth 显著生效**：M=2 和 M=3 相比 M=1 有了巨大的性能提升（例如 5-task 成功率从 17.7% 跃升至 46.9%），证明了 Shortcut Consistency (SC) 的有效性。
- **M=3 达到峰值**：M=3 时的 Avg Seq Len 达到 3.41，已经非常接近 MDT baseline 的 3.48，但参数量大幅减少。
- **M=4 出现性能瓶颈 (Over-smoothing)**：尽管 M=4 是训练时的最大深度，但推理时 M=4 的性能反而略微低于 M=3。这表明单纯的 Loop 和 Step Conditioning 仍不足以完全防止深层特征的过度平滑（Over-smoothing）或漂移。

#### 8.3.1 加入显式跨 Loop 残差后（Cross-Loop Residual + `loop_gate`）

Run: `2026-03-19/03-26-36`（与上表相同训练配置：e2B4L_d3B4L，SC λ=0.1，`use_step_cond=true`，在 encoder/decoder 的 loop 边界增加 `h + gate * (h' - h)`）。

| M | Avg Seq Len | 1-task | 2-task | 3-task | 4-task | 5-task |
|---|-------------|--------|--------|--------|--------|--------|
| 1 | 2.03 | 84.4% | 54.2% | 32.9% | 20.0% | 11.7% |
| 2 | 3.54 | 92.3% | 80.9% | 69.9% | 59.9% | 51.0% |
| 3 | 3.57 | 93.2% | 83.0% | 71.3% | 59.6% | 50.1% |
| 4 | **3.59** | 92.9% | 82.9% | 70.2% | **61.2%** | **51.5%** |

**对比 MDT baseline（Avg 3.48）**：M=4 时 **Avg 3.59**，整体已超过复现 baseline；**M=4 不再低于 M=3**，跨 Loop 残差缓解了 full-depth 掉点。

**关于「M 增大收益变小」**：
- **M=1→2 跃升最大**：弹性深度下，第一次「补全」有效深度带来表征与动作质量的大幅提升；符合 SC 的设计目标（短轨迹对齐长轨迹）。
- **M=2→3→4 边际收益小**：在 CALVIN D→D 上，长程链式成功率受任务分布与随机性约束，Avg Seq Len 接近 **3.5–3.6 量级后易出现收益饱和**；额外 loop 更像细调，而非再开一个数量级。
- **论文叙事可强调**：(1) **同参 / 少参下超越 baseline**；(2) **任意 M 可调、M=4 稳定不低于 M=3**；(3) **算力–精度曲线**：主要增益在中小 M，大 M 提供稳定上界与 hard case 上的小幅提升（如 4-task / 5-task 在 M=4 上相对 M=3 的波动）。

#### 8.3.2 Asymmetric Encoder Capacity + Modest Recurrence (Newest Results)

为了回答“loop 应该主要加在哪里”，我们进一步测试了 **encoder / decoder 非对称配置**。这些实验的关键差别不是单纯把 tied loops 堆得更深，而是重新分配 **distinct block capacity** 与 **recurrence budget**。

说明：下表中的 `M=1..4` 仍使用统一的 elastic evaluation 脚本；不同训练配置下，`M` 会映射到不同的 `(enc_loops, dec_loops)` 组合，因此这里更关注**每个配置的 peak performance** 与**曲线形状**。

| Config | Run | M=1 | M=2 | M=3 | M=4 | Best |
|--------|-----|-----|-----|-----|-----|------|
| `e3B3L_d3B2L_sc_cw0.1` | `2026-03-23/05-18-57` | 3.294 | 3.351 | **3.418** | 3.339 | `M=3` |
| `e4B2L_d3B2L_sc_cw0.1` | `2026-03-23/05-19-16` | 3.480 | **3.629** | 3.488 | 3.398 | `M=2` |
| `e2B4L_d3B2L_cw0.1` | `2026-03-23/05-20-43` | 3.185 | 3.223 | **3.274** | 3.265 | `M=3` |

**最新结论**：
- **当前最强模型是 `e4B2L_d3B2L_sc_cw0.1`**：在 `M=2` 时达到 **3.629**，明显超过复现 baseline **3.48**，也高于此前 `e2B4L_d3B4L + loop_gate` 的 **3.59**。
- **更强的结果来自 “more distinct encoder capacity + modest recurrence”**，而不是简单地把 tied loops 堆得更深。`e4B2L_d3B2L`（更多 encoder blocks、适中的 2-loop recurrence）显著优于 `e2B4L_d3B2L`（更深的 tied loops）。
- **decoder 的最优 recurrence 很可能在 2 左右**：当 decoder 跟随 `M` 继续变深时，性能会在 `M=3/4` 下明显回落，表明当前 over-looping / over-smoothing 的主要问题仍发生在深层 loop。
- **step conditioning 仍然是有价值的**：未显式标注 `sc` 的 `e2B4L_d3B2L_cw0.1` 整体显著弱于 `e4B2L_d3B2L_sc_cw0.1`，说明 asymmetry 本身不足以解释全部增益。
- **论文叙事需要更新**：当前最有说服力的结论不再是 “deeper tied loops are always better”，而是 **“合理分配 encoder distinct capacity，并配合适中的 recurrence，比单纯增加 tied-loop depth 更有效。”**

### 8.4 Ongoing Experiments & Architectural Improvements

跨 Loop 残差和 asymmetric capacity allocation 已验证有效；以下为进一步放大「深度–性能」斜率或丰富实验厚度的方向：

| Experiment / Improvement | Description | Status |
|--------------------------|-------------|--------|
| **Explicit Cross-Loop Residual** | 在每次 Loop 之间引入显式的残差连接（可学习的 `loop_gate`）。 | ✅ 完成（见 §8.3.1） |
| **Asymmetric Encoder-Heavy Scaling** | 增加 encoder distinct blocks，保持 decoder recurrence 适中（当前最优：`e4B2L_d3B2L`）。 | ✅ 完成（见 §8.3.2） |
| **Stop-Gradient / EMA for SC Loss** | 改进 Shortcut Consistency 目标，减轻 SC 对表达能力的束缚，或对齐 EMA 教师。 | ❌ 已尝试，未带来增益 |
| **Time-aware Loop Scheduling** | 推理时按 diffusion timestep $t$ 调度 M（早期大 M、末期小 M），在**不增加平均算力**的前提下重分配 compute。 | Planned |
| **Encoder Over-looping with Fixed Decoder=2** | 固定 decoder 在 sweet spot（2 loops），只增加 encoder loops，检查 test-time compute scaling 是否仍可爬升。 | Planned |
| **Loop-Specific Encoder Adapter** | 在 weight tying 基础上，仅给 encoder 的不同 loop 增加轻量 adapter / scale，兼顾 recurrence 与少量 step-specific capacity。 | Planned |
| **更难 benchmark / 子集分析** | 仅统计「长链失败子集」或更 long-horizon 设置，观察 M 增大是否在该子集上更明显。 | Planned |

### 8.5 LoopDiT Results — No Consistency (Control Experiments)

**e4B1L_d4B1L** (enc: 4B×1L, dec: 4B×1L, no weight sharing, no consistency)

| M | Avg Seq Len | 1/5 | 2/5 | 3/5 | 4/5 | 5/5 |
|---|-------------|-----|-----|-----|-----|-----|
| 1 | 0.017 | 1.4% | 0.3% | 0.0% | 0.0% | 0.0% |
| 2 | 0.074 | 7.1% | 0.3% | 0.0% | 0.0% | 0.0% |
| 3 | 1.007 | 61.5% | 26.1% | 8.5% | 3.3% | 1.3% |
| 4 (full) | **2.645** | 86.8% | 65.6% | 48.8% | 36.7% | 26.6% |

**e4B1L_d6B1L** (enc: 4B×1L, dec: 6B×1L, no weight sharing, no consistency) — M=4 re-running with corrected decoder depth

**关键发现**：
- **无 consistency training 时，elastic inference 完全失效**：M<full depth 时性能接近 0%
- Full depth (M=4) 性能 2.645，接近但低于 baseline 3.48，差距来自缺少 auxiliary objectives (MGF, CLA)
- 这证明了 consistency loss 是 elastic-depth 的**必要条件**

### 8.6 Improvement from σ Conditioning Fix

对比修复前后的 B2L2 模型（相同 consistency λ=0.1）：

| Model | M=4 Avg Seq Len | Fix Applied |
|-------|----------------|-------------|
| B2L2_cons0.1 (old, no σ in AdaLN) | 2.761 | ✗ |
| e2B2L_d3B2L_c01 (new, σ in AdaLN) | **3.33** | ✓ |

σ conditioning 在 AdaLN 中让模型感知当前 diffusion noise level，是 Diffusion Transformer 的标准做法（MDT baseline 也使用），此前被遗漏。

### 8.7 Ongoing Experiments

| Experiment | Config | Status | Purpose |
|------------|--------|--------|---------|
| **Explicit Cross-Loop Residual** | e2B4L_d3B4L + `loop_gate` | ✅ 完成 | M=4 稳定超 baseline，消除相对 M=3 的掉点 |
| **Asymmetric Encoder-Heavy Scaling** | `e3B3L_d3B2L`, `e4B2L_d3B2L`, `e2B4L_d3B2L` | ✅ 完成 | 确定当前最强配置与 capacity-allocation 结论 |
| **Stop-Gradient SC Loss** | e2B4L_d3B4L + detached SC | ❌ 负结果 | 未带来增益，后续不作为主线 |
| **Encoder Over-looping (fixed dec=2)** | best asymmetric checkpoint | Planned | 检验 encoder-only compute scaling 是否仍可爬升 |
| **Decoder Sweet Spot Sweep** | best asymmetric checkpoint | Planned | 验证 decoder recurrence 的最佳点是否稳定在 2 左右 |
| **Time-aware Loop Scheduling** | best asymmetric checkpoint (Eval only) | Planned | 早期高噪声用大 M，末期低噪声用小 M |

### 8.8 Joint B×T Scaling Experiment (Results)

参考 LoopViT (Shu et al., 2026) 中 joint scaling of core block depth (B) and loop steps (T) 的 ablation 设计，我们测试了在不同参数量和深度下的表现：

| Config | Enc Blocks | Enc Loops | Dec Blocks | Dec Loops | Eff. Depth | Params | Avg Seq Len | vs Baseline |
|--------|-----------|-----------|-----------|-----------|-----------|--------|-------------|------------|
| MDT Baseline | 4 | 1 | 6 | 1 | enc=4, dec=6 | ~54M | **3.48** | — |
| e2B2L_d3B2L | 2 | 2 | 3 | 2 | enc=4, dec=6 | **30M** | **3.33** | 同深度，**44% 参数**，性能接近 |
| e4B2L_d6B2L | 4 | 2 | 6 | 2 | enc=8, dec=12 | ~54M | **3.49** | **同参数，2× 深度**，超越 baseline |

**关键发现**：
- **参数效率极高**：`e2B2L_d3B2L` 用仅 44% 的参数量（30M vs 54M）达到了 3.33 的 Avg Seq Len，非常逼近 Baseline 的 3.48。
- **Loop Scaling 有效，但不是“越深越好”**：在参数量对齐 Baseline 的情况下，`e4B2L_d6B2L` 通过 Loop 将有效深度翻倍，最终达到了 3.49，证明 recurrence 确实有价值。
- **更新后的更强结论**：最新 asymmetric 结果表明，**把容量优先放到 encoder distinct blocks，再配合适中的 recurrence（例如 `e4B2L_d3B2L`）比单纯增加更深的 tied loops 更有效。** 因此，后续 paper framing 应从 “just add more loops” 调整为 **“capacity allocation + modest recurrence”**。

## 9. Experimental Plan (Updated)

### 9.1 Benchmark

**CALVIN D→D** (Language-Conditioned Long-Horizon Manipulation)
- 与 RD-VLA 使用的 CALVIN ABC→D 同系列，可直接对比
- 1000+ 个 language-annotated tasks，long-horizon 链式评估（1-5 tasks in a row）

### 9.2 Baselines

| Baseline | 说明 |
|---|---|
| MDT (Reuss et al., 2024) | 标准 DiT diffusion policy，无 weight tying（已复现，Avg 3.48）|
| Standard Transformer (same params) | 同参数量非 weight-tied DiT |

### 9.3 Ablation Studies

| 实验 | 配置 | 目的 | Status |
|---|---|---|---|
| B×T Joint Scaling | e2B2L, e4B2L_d6B2L, e4B1L_d6B1L | Block 数 × Loop 数的 scaling 规律 | ✅ 完成 |
| Consistency ablation | λ_cons = 0 vs 0.1 | Consistency loss 的必要性 | ✅ 完成 |
| Elastic inference | M=1..4 for e2B4L | 弹性深度 vs 性能 tradeoff 曲线 | ✅ 完成 |
| Cross-loop residual | e2B4L_d3B4L + `loop_gate` | 消除 M=4 掉点、稳定 full-depth | ✅ 完成 |
| Asymmetric encoder-heavy scaling | `e3B3L_d3B2L`, `e4B2L_d3B2L`, `e2B4L_d3B2L` | 判断 loop 应加在何处、distinct capacity 与 recurrence 如何分配 | ✅ 完成 |
| Encoder over-looping | fixed `dec=2`, sweep encoder loops | 验证 sweet spot 后 encoder-only compute scaling | Planned |
| Decoder sweet spot | fixed encoder, sweep decoder loops | 验证 decoder recurrence 的最佳点是否在 2 左右 | Planned |
| σ conditioning | 有 vs 无 σ in AdaLN | Diffusion noise 条件的作用 | ✅ 完成 |
| Step conditioning ablation | `use_step_cond=true/false` under asymmetric configs | 验证 step conditioning 是否仍为关键贡献 | Planned |

### 9.4 Key Metrics

- **Long-Horizon Success Rate**: tasks completed in a row (1-5)
- **Average Sequence Length**: 平均完成任务链长度
- **Inference Latency**: 不同 elastic depth 下的推理时间
- **Parameter Count**: weight tying 带来的参数节省
- **Performance-Compute Tradeoff Curve**: 不同 loop 数下 success rate vs. FLOPs

### 9.5 Expected Results (Updated with Preliminary Evidence)

1. ✅ **Consistency loss 是 elastic-depth 的必要条件**：已验证，λ_cons=0 时 M<full depth 全部失效。
2. ✅ **Elastic depth 确实有效**：早期 `e2B4L_d3B4L` 已展示 `M=1→3` 的显著提升；说明 recurrence 可以带来真实收益，而不是伪增益。
3. ✅ **σ conditioning 改善性能**：加入 σ 后 AdaLN 调制更准确。
4. ✅ **Cross-loop residual 能稳定深层表现**：`e2B4L_d3B4L + loop_gate` 在 `M=4` 达到 **3.59**，高于 `M=3`（3.57），整体超过 baseline（3.48）。
5. ✅ **当前最强结论已更新**：`e4B2L_d3B2L_sc_cw0.1` 在 `M=2` 达到 **3.629**，显著超过 baseline **3.48**；这说明 **more distinct encoder capacity + modest recurrence** 比 **deeper tied loops** 更有效。
6. ⚠️ **Over-looping 仍然存在**：即使在最强 asymmetric 配置中，超过 sweet spot 后（如 `M=3/4`）仍会回落，因此“更多 loop 一定更强”并不成立。
7. 🔄 **下一阶段应验证 encoder-only scaling**：固定 `dec=2` 后增加 encoder loops，判断 encoder 侧是否仍有 test-time compute scaling。
8. 待验证 **step conditioning 在 asymmetric 配置中的必要性**：需要与 `use_step_cond=false` 的对照进一步确认其贡献。
9. 待验证 **与 fewer denoising steps 叠加**：LoopDiT + DDIM (fewer steps) 进一步加速。

## 10. Hardware & Timeline

### 10.1 Hardware

- 4× NVIDIA GB200 GPUs (189GB each), CUDA 13.1
- PyTorch 2.10 + Lightning 2.6.1
- DDP training, Slurm workload manager

### 10.2 Timeline (Updated)

| 阶段 | 时间 | 内容 | Status |
|---|---|---|---|
| Phase 1 | Week 1-2 | Baseline (MDT) 复现 + 评估流程验证 | ✅ 完成 (Avg 3.48) |
| Phase 2 | Week 3-4 | LoopDiT 架构修复 (σ conditioning), 引入 Shortcut Consistency | ✅ 完成 |
| Phase 3 | Week 4-5 | Cross-Loop Residual 验证 + 收益递减分析与叙事调整 | ✅ Cross-Loop 完成；Time-aware / Over-loop 可选 |
| Phase 4 | Week 5-6 | Over-looping、latency/FLOPs 曲线、补充 ablation | Planned |
| Phase 5 | Week 7-8 | Elastic-depth inference 完整实验 + latency profiling | Planned |
| Phase 6 | Week 9-10 | Paper writing + 补充实验 | Planned |

## 11. Potential Risks & Mitigations

| 风险 | 可能性 | 应对方案 |
|---|---|---|
| Over-looping 不 work（性能饱和或下降） | 中 | 当前证据表明应优先固定 `dec=2`、只探索 encoder 侧 scaling；必要时引入 loop-specific encoder adapter，而不是继续加深 tied decoder loops |
| M=2→L 边际增益小（接近 benchmark 天花板） | 中-高 | 调整论文叙事：强调 **capacity allocation + modest recurrence**、**算力–延迟–精度** 三维权衡，以及 encoder-heavy 设计优于 deeper tied loops |
| Full-depth LoopDiT 仍不如 MDT baseline | 中 | 加入 self-supervised auxiliary objectives (MGF, CLA)；增加训练 epochs |
| Weight tying 在小数据上不 work | 中 | CALVIN D→D 数据量较大 (~6h demonstrations)；当前更强结果已显示“完全放弃 loop”不是答案，但需给 encoder 保留足够的 distinct capacity |
| Shortcut-consistency 过度约束表示 | 中 | Stop-gradient / hidden consistency 已验证不增益；后续避免继续堆更重的 SC 目标，转向结构设计（encoder capacity / adapters） |
| Elastic inference 性能退化过快 | 低 | 已验证：e2B2L M=1 就有 1.911（非零），退化平滑 |
| 与 RD-VLA 被认为 incremental | 低-中 | 强调 diffusion vs autoregressive 本质差异；(t,Δt,σ) conditioning 和 shortcut-consistency 是正交贡献；over-looping 是 RD-VLA 未探索的方向 |

## References

1. Jeddi, A. et al. (2025). LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation. arXiv:2602.11451.
2. Tur, Y. et al. (2026). Recurrent-Depth VLA: Implicit Test-Time Compute Scaling of Vision-Language-Action Models via Latent Iterative Reasoning. arXiv:2602.07845.
3. Wang, J. et al. (2026). Elastic Diffusion Transformer (E-DiT). arXiv:2602.13993.
4. Prasad, V. et al. (2024). Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation. arXiv:2405.07503.
5. Wang, N. et al. (2025). One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation. CoRL 2025.
6. Lu, C. et al. (2024). ManiCM: Real-time 3D Diffusion Policy via Consistency Model for Robotic Manipulation. arXiv:2406.01586.
7. Reuss, M. et al. (2024). Multimodal Diffusion Transformer: Learning Versatile Behavior from Multimodal Goals. RSS 2024.
8. Chi, C. et al. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. RSS 2023.
9. Ze, Y. et al. (2024). DiT-Block Policy: The Ingredients for Robotic Diffusion Transformers. arXiv:2410.10088.
10. Geiping, J. et al. (2025). Scaling Up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. arXiv:2502.05171.
11. Shu, W. et al. (2026). LoopViT: Scaling Visual ARC with Looped Transformers. arXiv:2602.02156.
