# OBA LoRA Structure Analysis: Diagnostic Report

## 结论

LoRA_B 的平均灵敏度是 LoRA_A 的 **8-13 倍**，但中位数相反（LoRA_A 中位数更高）。这表明灵敏度分布高度偏斜：少数 LoRA_B 层极其敏感，多数层灵敏度较低。

---

## 统计数据

### LoRA_A vs LoRA_B 总体统计 (Round 200)

| 实验 | 类型 | 数量 | Mean | Median | Max | Min |
|------|------|------|------|--------|-----|-----|
| C3 | LoRA_A | 196 | 2.01e-03 | 7.81e-04 | 9.05e-02 | 3.62e-05 |
| C3 | LoRA_B | 196 | 2.51e-02 | 3.35e-04 | 5.85e-01 | 5.21e-06 |
| C6 | LoRA_A | 196 | 1.85e-03 | 6.43e-04 | 1.35e-01 | 3.11e-05 |
| C6 | LoRA_B | 196 | 2.51e-02 | 3.24e-04 | 5.87e-01 | 2.81e-06 |
| C7 | LoRA_A | 196 | 3.74e-03 | 9.70e-04 | 2.00e-01 | 3.44e-05 |
| C7 | LoRA_B | 196 | 3.05e-02 | 4.82e-04 | 6.75e-01 | 1.12e-06 |

### B/A 灵敏度比

| 实验 | B_mean / A_mean |
|------|----------------|
| C3 | **12.49x** |
| C6 | **13.52x** |
| C7 | **8.16x** |

### 每投影类型灵敏度 (C7, Round 200)

| Projection | LoRA_A mean | LoRA_B mean | B/A ratio |
|------------|-------------|-------------|-----------|
| q_proj | 6.08e-04 | 4.78e-04 | 0.79x |
| k_proj | 5.60e-04 | 2.80e-05 | 0.05x |
| v_proj | 4.13e-04 | 7.22e-05 | 0.17x |
| o_proj | 1.22e-03 | 4.59e-04 | 0.38x |
| **gate_proj** | **3.10e-03** | **1.65e-01** | **53.3x** |
| **up_proj** | **7.88e-03** | **4.51e-02** | **5.7x** |
| down_proj | 1.24e-02 | 1.79e-03 | 0.14x |

---

## 分析

### 1. LoRA_B 敏感度远高于 LoRA_A

LoRA 的前向传播: `output = x · A · B`，其中 A 是降维矩阵 (in→r)，B 是升维矩阵 (r→out)。

- **B 矩阵直接决定输出**: B 的扰动直接影响下游层的输入
- **A 矩阵仅影响中间表示**: A 的扰动经过 B 的线性变换后被"稀释"

这与直觉一致: B 矩阵承载任务适配信息，对量化更敏感。

### 2. 高度偏斜分布

LoRA_B 的 mean/median 比值:
- C3: 2.51e-2 / 3.35e-4 = **75x**
- C7: 3.05e-2 / 4.82e-4 = **63x**

这意味着少数 LoRA_B 层（gate_proj、up_proj 的高层）的灵敏度比中位数高 60-75 倍。OBA 对这些层分配高比特、对低灵敏度层分配低比特，是合理的资源分配策略。

### 3. MLP 层主导

gate_proj 和 up_proj 的 LoRA_B 灵敏度远高于 attention 层:
- gate_proj LoRA_B: mean=1.65e-1, max=6.75e-1
- attention q_proj LoRA_B: mean=4.78e-4

这表明 **MLP 的 gate/up 投影是任务适配的核心**，量化时应优先保护。

### 4. OBA 的比特分配策略

基于以上分析，OBA 应该:
- 对 gate_proj.up_proj 的 LoRA_B 分配 7-8 bit
- 对 k_proj.v_proj 的 LoRA_B 分配 4 bit
- 对 LoRA_A 各层分配较低比特（中位数较高但无极端值）

这与实测的通信趋势一致: C3 round 0 的 avg_bits=5.21，通过 OBA 优化后降至 4.16。

---

## lora_structure_analysis.csv

已保存至 `draw_fig/paper_figures_v3/lora_structure_analysis.csv`（逐层数据）和 `lora_structure_analysis_summary.csv`（汇总统计）。
