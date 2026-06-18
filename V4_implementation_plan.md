# FedQAT-Math V4: Implementation Plan

## Status

**Phase 1 (Offline Analysis): ✅ COMPLETE**

- T1: Sensitivity Gini ✅
- T4: Convergence Bound Plots ✅
- T5: Pareto Frontier ✅

**Phase 2 (GPU Experiments): ⏳ WAITING FOR GPU**

- T2: BLUE D1-D4 experiments
- T3: LQC schedule comparison experiments

---

## Phase 1 Results Summary

### T1: Sensitivity Concentration (Gini)

| Experiment | Round 0 | Round 100 | Round 200 | Trend |
|-----------|---------|-----------|-----------|-------|
| C3 (OBA) | 0.0000 | 0.8995 | 0.9004 | ↑ |
| C6 (OBA+BLUE) | 0.0000 | 0.8880 | 0.9117 | ↑ |
| C7 (Full) | 0.0000 | 0.8978 | 0.9035 | ↑ |

- Gini 从 0（均匀）增至 ~0.9（高度集中）
- Top 5 层占总灵敏度 37-40%，Top 10 占 50-55%
- LoRA_B Gini (0.87-0.88) > LoRA_A Gini (0.66-0.76)

**结论: OBA 有效是因为灵敏度高度集中，少数层承载大部分信息。**

### T4: Convergence Bound

输出文件:
- `fig_t4_convergence_bound.png/pdf` — 四指标时间线
- `fig_t4_c7_detail.png/pdf` — C7 三误差对比

### T5: Pareto Frontier

Pareto 最优集合: **C0, C1, C2, C7**

| Exp | Comm (GB) | Loss | 状态 |
|-----|-----------|------|------|
| C0 (FP16) | 241.83 | 2.2488 | Pareto |
| C1 (8-bit) | 120.91 | 2.3404 | Pareto |
| C2 (4-bit) | 60.46 | 2.5660 | Pareto |
| **C7 (Full V3)** | **68.61** | **2.3454** | **Pareto** |
| C3 (OBA) | 83.28 | 2.3460 | 被 C7 支配 |
| C4 (BLUE) | 90.69 | 2.4541 | 被 C1 支配 |
| C5 (LQC) | 90.69 | 2.9373 | 被 C2 支配 |

**C7 是唯一 V3 方法进入 Pareto 集合: 0.28x 通信, loss 仅增 0.097。**

---

## Phase 2: GPU Experiments Plan

### 需要的新实验

| ID | 目标 | 配置 | 来源模块 |
|----|------|------|----------|
| D1 | BLUE 异质性 α=0.5 | B2, dirichlet_alpha=0.5, 200 rounds | T2 |
| D2 | BLUE 异质性 α=0.1 | B2, dirichlet_alpha=0.1, 200 rounds | T2 |
| D3 | BLUE 异质性 α=0.01 | B2, dirichlet_alpha=0.01, 200 rounds | T2 |
| D4 | 人工比特不平衡 | B6 (新), client_bits=[8,6,4,2], 200 rounds | T2 |
| T3-S8 | LQC 对比: 静态 8-bit | B4 (OBA), avg_bit=8, 200 rounds | T3 |
| T3-S6 | LQC 对比: 静态 6-bit | B4, avg_bit=6, 200 rounds | T3 |
| T3-S4 | LQC 对比: 静态 4-bit | B4, avg_bit=4, 200 rounds | T3 |
| T3-LIN | LQC 对比: 线性调度 | B5, schedule=linear, 200 rounds | T3 |
| T3-LOG | LQC 对比: 对数调度 | B5, schedule=logarithmic, 200 rounds | T3 |

共 9 个新实验，每个约 17 小时。

### 代码修改需求

#### 1. D4: 新增 ablation B6 (人工比特不平衡)

```python
# main_cen_sft_v3.py
ABLATION in ['B6']  →  USE_OBA=False, USE_BLUE=True, USE_LQC=False
新增参数: --v3_client_bitwidths "8,6,4,2"
```

在客户端循环中:
```python
if ABLATION == 'B6':
    client_bits_list = [int(b) for b in args.v3_client_bitwidths.split(',')]
    client_fixed_bits = client_bits_list[client % len(client_bits_list)]
    for name, param in model.named_parameters():
        if param.requires_grad and ('lora_A' in name or 'lora_B' in name):
            round_bit_allocation[name] = client_fixed_bits
```

#### 2. T3: LQC 调度类型参数化

```python
# 新增参数
--v3_schedule_type  choices=['static','linear','logarithmic']
```

修改 LQC 类:
```python
class LQC:
    def get_target_bitwidth(self, t):
        if self.schedule_type == 'linear':
            return b_max - (b_max - b_min) * t / T
        elif self.schedule_type == 'logarithmic':
            return b_min + alpha * log(T / max(t, 1))
        elif self.schedule_type == 'static':
            return self.static_bits
```

#### 3. T1/T2: 每轮灵敏度 Gini + BLUE 退化指标 (已有日志可用)

无需代码修改，离线计算即可。

### GPU 排期建议

| 优先级 | 实验 | 原因 |
|--------|------|------|
| P0 | D1-D3 | 验证 BLUE 退化理论 |
| P1 | D4 | 验证人工异质性下 BLUE 效果 |
| P2 | T3-S8/S6/S4 | 静态基线对比 |
| P3 | T3-LIN/LOG | 调度最优性验证 |

建议串行执行（仅 GPU 3），约 9 × 17h ≈ 6.4 天。
或等 GPU 0-2 释放后并行 4 路，约 2 天完成。

### 输出文件清单

Phase 1 已生成:
- `draw_fig/paper_figures_v3/sensitivity_gini.csv`
- `draw_fig/paper_figures_v3/fig_t4_convergence_bound.png/pdf`
- `draw_fig/paper_figures_v3/fig_t4_c7_detail.png/pdf`
- `draw_fig/paper_figures_v3/fig_t5_pareto.png/pdf`
- `draw_fig/paper_figures_v3/lora_structure_analysis.csv`
- `BLUE_analysis.md`
- `LQC_analysis.md`
- `OBA_structure_analysis.md`

Phase 2 待生成:
- D1-D4: `convergence_statistics.csv`, `aggregation_variance_analysis.csv`
- T2: `blue_degeneracy.csv`
- T3: `schedule_comparison.csv`
- 合并 Pareto 图 (C0-C7 + D1-D4 + T3)
