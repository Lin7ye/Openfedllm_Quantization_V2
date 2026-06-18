# FedQAT-Math V3 Diagnostic Tasks

当前 C0-C7 已完成。

在申请新的 GPU 资源之前，先完成以下离线分析。

---

## Task 1: BLUE Analysis

目标：

判断 BLUE 无效是理论退化还是实现问题。

优先使用已有实验：

- C4
- C6
- C7

不要重新训练。

---

请检查：

### 1. 每轮 client variance

输出：

client_variance_analysis.csv

记录：

- round
- client_id
- quant_variance
- local_variance
- total_variance
- blue_weight

---

### 2. 权重分析

统计：

每轮：

max(weight)-min(weight)

计算：

mean weight spread

判断：

是否长期接近 0

---

### 3. BLUE 退化原因

分析：

如果：

v1≈v2≈v3≈v4

则证明：

BLUE 理论退化为 FedAvg

否则：

排查实现问题

---

最终回答：

BLUE 无效是：

A. 理论退化

还是

B. 实现错误

---

## Task 2: LQC Analysis

目标：

确认 LQC 是否真正控制量化位宽。

优先使用：

- C5
- C7

已有日志

不要重新训练。

---

请检查：

### 1. target_bitwidth

### 2. actual_bitwidth

### 3. communication_cost

### 4. E_A

---

验证：

C5(B3)

是否满足：

actual_bitwidth 随 round 变化

---

如果：

target_bitwidth 变化

但 actual_bitwidth 不变化

则判定：

LQC-only 失效

---

分析：

LQC 是否仅在 OBA 启用时生效

并指出具体代码位置

---

## Task 3: OBA Existing Analysis

使用已有：

layer_sensitivity.csv

无需训练

统计：

- LoRA_A sensitivity
- LoRA_B sensitivity

计算：

mean
median
max

输出：

lora_structure_analysis.csv

并计算：

Sensitivity(B)/Sensitivity(A)

平均倍率

---

## Deliverables

输出：

1. BLUE_analysis.md
2. LQC_analysis.md
3. OBA_structure_analysis.md

以及：

是否需要新实验的建议。

禁止直接启动新的训练任务。