# FedQAT-Math V3: Optimization-Theoretic Framework Specification

## Objective

FedQAT-Math V2 demonstrated that adaptive quantization can significantly reduce communication cost during federated LoRA fine-tuning.

However, V2 remains largely heuristic.

The goal of V3 is:

> Reformulate federated quantization as a constrained optimization problem and redesign all adaptive modules from optimization-theoretic principles.

The primary research question becomes:

[
\min
\text{Optimization Error}
]

subject to

[
\text{Communication Cost}
\le
B_{total}
]

where:

[
B_{total}
]

is the total communication budget.

REAL-Prover and FATE-M remain evaluation-only.

---

# Theoretical Structure

FedQAT-V3 studies quantization from three orthogonal dimensions.

| Dimension | Optimization Target             |
| --------- | ------------------------------- |
| Layer     | Optimal Bit Allocation          |
| Client    | Optimal Aggregation             |
| Time      | Optimal Quantization Scheduling |

---

# Module 1

# OBA

Optimal Bit Allocation

---

## Problem Formulation

For layer l:

Sensitivity:

[
S_l
===

EMA_G(l)
\cdot
|W_l|_F^2
]

Parameter count:

[
P_l
===

|\theta_l|
]

Bitwidth:

[
b_l
]

Quantization distortion:

[
D_l
===

S_l
2^{-2b_l}
]

Total distortion:

[
D
=

\sum_l D_l
]

Communication constraint:

[
\sum_l
b_l P_l
\le
B_{total}
]

---

## Optimization Objective

Solve:

[
\min_{b_l}
\sum_l
S_l
2^{-2b_l}
]

subject to:

[
\sum_l
b_l P_l
\le
B_{total}
]

---

## Continuous Solution

Theoretical optimum:

[
b_l^*
=====

C
+
\frac12
\log_2
\left(
\frac{S_l}{P_l}
\right)
]

---

## Discrete Approximation

Actual hardware supports only integer bitwidth.

Therefore:

1. Compute continuous optimum.

2. Round to nearest integer.

3. Apply greedy adjustment until communication budget is satisfied.

This module should output:

* continuous solution
* discrete solution
* communication gap
* distortion gap

for later approximation analysis.

---

# Module 2

# BLUE Aggregation

Minimum Variance Federated Estimation

---

## Client Update Model

[
\theta_i
========

\theta^*
+
\epsilon_i
]

where:

[
\epsilon_i
==========

\epsilon_i^{quant}
+
\epsilon_i^{local}
]

---

## Variance Model

Quantization variance:

[
\sigma_{q,i}^2
==============

\frac{\Delta_i^2}{12}
]

Local optimization variance:

[
\sigma_{l,i}^2
==============

\frac{c}{n_i}
]

Total variance:

[
v_i
===

\sigma_{q,i}^2
+
\sigma_{l,i}^2
]

---

## Optimization Objective

Find:

[
w_i
]

that minimizes:

[
Var(\theta_g)
=============

\sum_i
w_i^2
v_i
]

subject to:

[
\sum_i w_i = 1
]

---

## Closed Form Solution

[
w_i^*
=====

\frac{1/v_i}
{\sum_j 1/v_j}
]

---

## Required Validation

Record:

* variance reduction vs FedAvg
* variance reduction vs VAFA

Output:

aggregation_variance_analysis.csv

---

# Module 3

# LQC

Logarithmic Quantization Curriculum

---

## Objective

Minimize cumulative quantization error under communication constraints.

---

## Communication Model

Communication cost:

[
C_t
===

k b_t
]

Quantization variance:

[
\sigma_Q^2(b_t)
\propto
2^{-2b_t}
]

---

## Optimization Problem

[
\min_{b_t}
\sum_t
\eta_t
\sigma_Q^2(b_t)
]

subject to:

[
\sum_t C_t
\le
C_{total}
]

---

## Theoretical Schedule

Use logarithmic decay:

[
b_t
===

b_{min}
+
\alpha
\log
\left(
\frac{T}{t}
\right)
]

where:

[
\alpha
======

\frac
{b_{max}-b_{min}}
{\log(T)}
]

This guarantees:

[
b_1=b_{max}
]

[
b_T=b_{min}
]

exactly.

---

## Logging

Store:

* target bitwidth
* actual bitwidth
* communication cost
* gradient norm

---

# Module 4

# Error Tracking

Important:

These are proxy metrics.

They are NOT claimed to be exact optimization error.

---

Track independently.

Do NOT sum them directly.

---

Layer Distortion

[
E_G
===

\sum_l
S_l
2^{-2b_l}
]

---

Aggregation Variance

[
E_V
===

\sum_i
w_i^2
v_i
]

---

Scheduling Quantization Level

[
E_A
===

2^{-2b_t}
]

---

Store:

* E_G
* E_V
* E_A

independently.

---

# Module 5

# Convergence Analysis Support

New Requirement

The implementation must collect all quantities required for future convergence proofs.

Per round record:

[
|\nabla f(\theta_t)|^2
]

[
E_G
]

[
E_V
]

[
E_A
]

[
CommunicationCost_t
]

---

Output:

convergence_statistics.csv

---

# Additional Experiments

Existing:

A0-A7

remain unchanged.

---

New:

B1

OBA

---

B2

BLUE

---

B3

LQC

---

B4

OBA + BLUE

---

B5

OBA + BLUE + LQC

---

# Required Figures

Figure 1

Layer Sensitivity Distribution

---

Figure 2

Continuous vs Discrete Bit Allocation

---

Figure 3

Aggregation Variance Comparison

FedAvg vs VAFA vs BLUE

---

Figure 4

Bitwidth Schedule

---

Figure 5

Communication Cost

---

Figure 6

Pareto Frontier

Communication vs Loss

---

# Success Criterion

V3 is successful if it demonstrates:

1. Communication-efficient optimization.

2. Lower estimated quantization distortion.

3. Lower aggregation variance.

4. Support for convergence analysis.

5. Preservation of training stability.

Performance gains are desirable but secondary.

The primary objective is establishing a theoretically grounded federated quantization optimization framework.
