
---

# FedQAT-Math V3 Design Decisions

## 1. OBA Communication Budget (B_{total})

### Decision

不要写死为固定字节数。

定义：

[
B_{total}
=========

\bar b \cdot \sum_l P_l
]

其中：

[
\bar b
]

表示目标平均位宽。

默认：

```python
avg_bit_budget = 6
```

因此：

```python
B_total = avg_bit_budget * total_parameters
```

### Reason

V2 的 baseline 本质上是：

```text
8bit / 6bit / 4bit
```

平均大约：

```text
0.3×8 + 0.4×6 + 0.3×4
≈ 6 bit
```

因此：

```text
avg_bit_budget = 6
```

是最公平的比较。

### Implementation

新增参数：

```bash
--v3_avg_bit_budget 6
```

自动计算：

```python
B_total = avg_bit_budget * sum(P_l)
```

不要使用固定 MB。

---

## 2. OBA Bitwidth Range

### Decision

保持：

```python
b_min = 4
b_max = 8
```

### Reason

当前实验体系全部建立在：

```text
INT4
INT6
INT8
```

上。

直接开放 INT2：

```text
2bit
```

会导致：

* 训练不稳定
* Loss 爆炸
* 很难和 V2 对比

以后可以做：

```text
V3.1
```

再研究 INT2。

---

## 3. BLUE Local Variance Constant c

### Decision

不要固定。

采用：

[
\sigma_{l,i}^{2}
================

c_t/n_i
]

其中：

[
c_t
===

EMA(|\nabla\theta|^2)
]

即：

```python
c = ema_gradient_norm_sq
```

### Reason

这是目前最合理的方案。

因为：

[
\text{gradient variance}
]

本来就是 local optimization noise 的代理。

比：

```python
c = 1
```

强得多。

---

### Fallback

如果梯度不可获得：

```python
c = 1.0
```

作为退化情况。

新增：

```bash
--v3_local_variance_mode
adaptive|constant
```

默认：

```text
adaptive
```

---

## 4. LQC Total Rounds T

### Decision

直接使用：

```python
T = fed_args.num_rounds
```

即：

```python
T = 500
```

### Reason

理论推导中的：

[
T
]

就是总通信轮数。

不需要额外参数。

---

## 5. Communication Constant k

### Decision

定义：

[
k
=

P_{total}
]

因此：

[
C_t
===

P_{total} \cdot b_t
]

### Reason

对于理论分析：

[
P_{total}
]

即可。

不需要转 MB。

记录：

```python
communication_bits
```

即可。

---

## 6. BLUE Numerical Stability

### Decision

增加：

[
v_i
===

\max(v_i,10^{-6})
]

实现：

```python
v_i = max(v_i, 1e-6)
```

---

### Fairness Clip

删除。

不要保留：

```python
w_min
```

不要 clip。

因为：

BLUE 的理论最优性依赖：

[
w_i
===

\frac{1/v_i}
{\sum_j1/v_j}
]

clip 会破坏最优性。

---

## 7. OBA Lagrange Multiplier and Greedy Adjustment

### Decision

### Step 1

连续解：

[
b_l^*
=====

C+
\frac12\log_2
\left(
\frac{S_l}{P_l}
\right)
]

其中：

[
C
=

\frac{
B_{total}
---------

\frac12
\sum_l
P_l
\log_2(S_l/P_l)
}
{
\sum_l P_l
}
]

直接闭式求解。

不要二分搜索。

---

### Step 2

clip：

```python
b_l = clip(b_l, 4, 8)
```

---

### Step 3

round：

```python
b_l = round(b_l)
```

---

### Step 4

Greedy Adjustment

若：

```python
current_budget > B_total
```

则：

计算每减少 1bit 带来的失真增量：

[
\Delta D_l
==========

S_l
(
2^{-2(b_l-1)}
-------------

2^{-2b_l}
)
]

优先选择：

```python
ΔD_l 最小
```

的层减 1 bit。

---

若：

```python
current_budget < B_total
```

则：

计算每增加 1bit 带来的失真下降：

[
\Delta D_l
==========

S_l
(
2^{-2b_l}
---------

2^{-2(b_l+1)}
)
]

优先给：

```python
ΔD_l 最大
```

的层加 1 bit。

---

这样才能得到：

```text
distortion_gap
```

并支持后续 Approximation Analysis。

---

## 8. Gradient Norm Source

### Decision

不要额外 forward/backward。

使用：

```python
GradientCaptureCallback
```

已经记录的梯度。

客户端上传：

```python
||g_i||²
```

然后：

[
||g_t||^2
=========

\sum_i
w_i
||g_i||^2
]

作为全局代理。

---

## 9. Reuse V2 Infrastructure

### Decision

同意。

保留：

```text
GradientCaptureCallback
LoRA-only quantization
Argparse framework
Logging system
```

全部复用。

---

## 10. Model and Dataset

### Decision

完全保持 V2。

```text
Qwen2.5-Math-7B
state_tactic_pairs
rank=8
seq_length=8192
batch_size=1
gradient_accumulation=16
```

不修改。

否则实验不可比较。

---

## 11. Output Directory

### Decision

沿用 V2。

格式：

```text
outputs/
└── {model}_{dataset}_{exp}_{timestamp}/
```

新增：

```text
aggregation_variance_analysis.csv
convergence_statistics.csv
layer_sensitivity.csv
oba_bit_allocation.csv
lqc_schedule.csv
```

---

## 12. Relationship Between V2 and V3

### Decision

V2 永久保留。

不要替换。

实验体系：

```text
A0-A7  -> V2 Baselines
B1-B5  -> V3 Theory Modules
```

最终论文：

```text
Section 5.1
V2 Ablation (A0-A7)

Section 5.2
V3 Optimization Analysis (B1-B5)
```

这样可以证明：

```text
Heuristic Design
      ↓
Optimization-Theoretic Design
```

的提升过程。

---


