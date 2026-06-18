# FedQAT-Math V4: Theory Consolidation and Convergence Analysis Framework

## Objective

FedQAT-Math V3 successfully established an optimization-theoretic federated quantization framework.

Experimental findings reveal:

* OBA consistently reduces communication while preserving performance.
* LQC further improves communication efficiency when combined with OBA.
* BLUE often degenerates to FedAvg under moderate client heterogeneity.
* All optimization proxies are now available.

The goal of V4 is:

> Explain WHY the observed behavior occurs and establish theoretical guarantees.

V4 is therefore theory-driven rather than module-driven.

---

# Core Research Questions

## Q1

Why does OBA work?

Can communication reduction be theoretically linked to layer sensitivity concentration?

---

## Q2

Why does BLUE degenerate?

Under what conditions does BLUE provide non-trivial gains over FedAvg?

Can we derive a heterogeneity threshold?

---

## Q3

Can FedQAT be viewed as a constrained optimization algorithm?

Can communication and optimization error be jointly characterized?

---

# Module T1

# OBA Theory

Sensitivity Concentration Analysis

---

## Observation

V3 discovered:

LoRA_B sensitivity is

8x–13x

larger than LoRA_A on average.

Furthermore:

gate_proj LoRA_B

dominates all layers.

---

## Required Analysis

Compute:

Sensitivity Gini coefficient

for every round.

Define:

G_t

=

Gini(S_t)

---

## Goal

Quantify sensitivity concentration.

Expected finding:

Training gradually concentrates sensitivity into a small subset of LoRA_B layers.

---

## Additional Metrics

Store:

sensitivity_gini.csv

containing:

round
gini
top1_share
top5_share
top10_share

---

## Theoretical Direction

Prove:

If sensitivity distribution becomes increasingly concentrated,

then optimal bit allocation achieves larger communication savings than uniform allocation.

Target theorem:

Communication gain increases with sensitivity concentration.

---

# Module T2

# BLUE Degeneration Analysis

---

## Observation

V3 shows:

variance_reduction ≈ 0

despite BLUE implementation being correct.

---

## Goal

Determine when BLUE differs from FedAvg.

---

## Heterogeneity Index

Define:

H

=

max_i(v_i)
/
min_i(v_i)

where:

v_i

=

σ²_q,i
+
σ²_l,i

---

## Required Logging

Store:

blue_degeneracy.csv

containing:

round
H
max_variance
min_variance
effective_clients

---

## Degeneracy Criterion

BLUE degenerates if:

H < 2

approximately.

Expected:

Current experiments satisfy:

H ≈ 1

which explains observed behavior.

---

## Additional Controlled Experiments

Run:

D1

Dirichlet α=0.5

D2

Dirichlet α=0.1

D3

Dirichlet α=0.01

D4

Artificial bitwidth imbalance

Client 1: 8-bit

Client 2: 6-bit

Client 3: 4-bit

Client 4: 2-bit

Goal:

Increase variance heterogeneity.

Measure:

BLUE variance reduction.

---

## Theoretical Goal

Derive:

BLUE gain

as a function of

H.

Target result:

BLUE ≈ FedAvg when H→1.

BLUE gain increases monotonically with H.

---

# Module T3

# LQC Optimality Analysis

---

## Observation

LQC only becomes effective through OBA.

Thus:

LQC acts as a budget scheduler rather than an independent quantizer.

---

## Reformulation

View:

b_t

as a communication control variable.

---

## Required Analysis

Compare:

1. Static 8-bit

2. Static 6-bit

3. Static 4-bit

4. Linear schedule

5. Logarithmic schedule

---

## Metrics

Store:

schedule_comparison.csv

containing:

schedule_type
final_loss
communication_cost
E_A

---

## Goal

Determine whether logarithmic scheduling is close to optimal.

---

## Theoretical Direction

Analyze:

min Σ η_t 2^{-2b_t}

subject to

Σ b_t ≤ B

Investigate whether logarithmic schedules approximate the optimal solution.

---

# Module T4

# Unified Convergence Bound

---

## Objective

Use collected statistics to derive a convergence theorem.

---

## Optimization Error Model

Define:

E_total

≤

Optimization Error
+
Quantization Error
+
Aggregation Error

---

## Quantization Component

Use:

E_G

---

## Aggregation Component

Use:

E_V

---

## Scheduling Component

Use:

E_A

---

## Required Validation

Plot:

1. grad_norm_sq

2. E_G

3. E_V

4. E_A

on the same timeline.

---

## Goal

Determine empirical correlation between optimization progress and each proxy.

---

# Module T5

# Pareto Frontier Analysis

---

## Objective

Characterize communication-performance tradeoff.

---

## Required Experiments

Collect:

C0-C7

plus

D1-D4.

---

## Plot

Communication Cost

vs

Final Loss

---

## Additional Metrics

Compute:

Communication Efficiency

=

Loss Improvement
/
Communication Cost

---

## Goal

Identify Pareto-optimal operating points.

---

# Expected Paper Contribution

The paper should evolve from:

"Adaptive Quantization Works"

to

"Federated Quantization Can Be Formulated as a Constrained Optimization Problem With Provable Communication Benefits."

---

# Success Criterion

V4 succeeds if it demonstrates:

1. Sensitivity concentration explains OBA gains.

2. Variance heterogeneity explains BLUE gains and failures.

3. LQC can be interpreted as communication-budget control.

4. A convergence bound using E_G, E_V, and E_A is established.

5. Communication-performance Pareto frontiers are characterized.

Performance improvements remain secondary.

The primary goal is theoretical understanding and convergence analysis.
