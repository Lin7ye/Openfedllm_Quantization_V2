# FedQAT-Math V2 Refactor Specification

## Project Objective

Refactor the current FedQAT-Math framework into a theoretically grounded Federated Quantization-Aware LoRA Fine-Tuning framework.

The primary research goal is:

> Study how quantization affects federated optimization dynamics and communication efficiency during LoRA fine-tuning.

REAL-Prover and FATE-M are evaluation-only components.

They must NEVER participate in:

- training
- bit allocation
- aggregation weighting
- curriculum scheduling

Pass@k metrics are final evaluation metrics only.

---

# Overall Architecture

Current Pipeline:

Client Training
    ↓
Dynamic Bit Allocation (DBA)
    ↓
Quantization
    ↓
Mixed Precision Aggregation (MPA)
    ↓
Quantization Curriculum (QC)
    ↓
Global Model

Refactored Pipeline:

Client Training
    ↓
Gradient-Aware Dynamic Bit Allocation (GADBA)
    ↓
Quantization
    ↓
Variance-Aware Federated Aggregation (VAFA)
    ↓
Adaptive Quantization Curriculum (AQC)
    ↓
Global Model

---

# Module A

# Gradient-Aware Dynamic Bit Allocation (GADBA)

## Motivation

Current sensitivity score:

S_l = ||W_l||_1 * E(|A_l|) / (||W_l||_2 + eps)

is heuristic and not directly connected to optimization dynamics.

We replace it with a gradient-aware sensitivity metric inspired by HAWQ.

---

## Scope

Apply ONLY to LoRA parameters.

Do NOT use frozen backbone weights.

For each trainable LoRA module:

- LoRA_A
- LoRA_B

compute sensitivity.

---

## Gradient Statistics

Let

g_l(t)

denote LoRA gradient at communication round t.

Maintain EMA statistics:

EMA_G_l(t)
=
β EMA_G_l(t−1)
+
(1−β)||g_l(t)||_F²

Default:

β = 0.9

where

||·||_F

is Frobenius norm.

---

## Weight Statistics

Compute:

WNorm_l
=
||W_l||_F²

where

W_l

denotes trainable LoRA parameters.

---

## Sensitivity Score

Define:

S_l
=
EMA_G_l × WNorm_l

Interpretation:

Large gradient
+
Large parameter magnitude

⇒ quantization error more likely to affect optimization.

---

## Bit Allocation

At each communication round:

1. Compute S_l for all LoRA layers.
2. Rank layers descending.

Assign:

Top 30%
    → 8 bit

Middle 40%
    → 6 bit

Bottom 30%
    → 4 bit

---

## Update Frequency

Once per communication round.

Do NOT update per mini-batch.

---

# Module B

# Variance-Aware Federated Aggregation (VAFA)

## Motivation

Current weighting:

w_i ∝ n_i × (bit_i / bit_max)^2

is empirical.

We replace it with a variance-aware weighting scheme.

---

## Quantization Noise Model

Assume uniform quantization.

For client i:

bitwidth:

b_i

Quantization step:

Δ_i
=
(max_i − min_i)
/
(2^{b_i} − 1)

Quantization variance:

σ_i²
=
Δ_i² / 12

---

## Practical Issue

Strict inverse variance weighting:

w_i
∝
n_i / σ_i²

may overly suppress low-bit clients.

Example:

8-bit vs 4-bit

weight ratio ≈ 256 : 1

which may cause client starvation.

---

## Temperature-Smoothed Precision Weight

Define:

p_i
=
exp(τ · b_i)

Default:

τ = 1.0

---

## Aggregation Weight

w_i
=
(n_i · p_i)
/
Σ_j (n_j · p_j)

where

n_i

is local sample count.

---

## Fairness Constraint

Minimum client weight:

w_min = 0.05

If:

w_i < w_min

clip to:

w_min

and renormalize.

---

## Aggregation Rule

Global LoRA parameters:

θ_global
=
Σ_i w_i θ_i

---

# Module C

# Adaptive Quantization Curriculum (AQC)

## Motivation

Current curriculum:

30%-40%-30%

is manually designed.

We replace it with a gradient-driven schedule.

---

## Global Gradient Statistics

Let:

g(t)

denote average LoRA gradient norm at communication round t.

Maintain EMA:

EMA_g(t)
=
β EMA_g(t−1)
+
(1−β)||g(t)||

β = 0.9

Store:

EMA_g(0)

at initialization.

---

## Progress Ratio

r_t
=
clip(
EMA_g(t) / EMA_g(0),
0.1,
1.0
)

---

## Bitwidth Schedule

Default:

b_min = 4

b_max = 8

Define:

b_t
=
b_min
+
(b_max − b_min) r_t²

Interpretation:

Early training:
large gradients
→ high precision

Late training:
small gradients
→ lower precision

---

## Usage

AQC produces a target global bitwidth.

Example:

b_t = 7.3

Mapping:

7.0~8.0 → prefer 8-bit

5.5~7.0 → prefer 6-bit

4.0~5.5 → prefer 4-bit

This acts as a global modifier on GADBA.

---

# Communication Cost Tracking

For each communication round:

Comm_t
=
Σ_i
(ParameterCount_i × Bitwidth_i)

Total communication:

TotalComm
=
Σ_t Comm_t

Report:

- MB
- GB
- Communication reduction ratio

---

# Training Metrics

Log every communication round:

train_loss

validation_loss

average_bitwidth

communication_cost

gradient_norm

client_weight_distribution

estimated_quantization_variance

---

# Evaluation Protocol

IMPORTANT:

REAL-Prover must remain evaluation-only.

No proof-search information may enter training.

No Pass@k signal may enter training.

---

## Evaluation Metrics

After training:

Run REAL-Prover.

Report:

Pass@1

Pass@8

Pass@32

Pass@64

Success Rate

Average Proof Length

---

# Required Ablation Studies

## Baselines

A0

Full Precision LoRA

---

A1

Static 8-bit

---

A2

Static 4-bit

---

## Module Ablations

A3

GADBA only

---

A4

VAFA only

---

A5

AQC only

---

A6

GADBA + VAFA

---

A7

GADBA + VAFA + AQC

---

# Required Analysis

## Convergence

Plot:

training loss vs communication rounds

validation loss vs communication rounds

---

## Communication Efficiency

Plot:

communication cost vs rounds

average bitwidth vs rounds

---

## Aggregation Analysis

Plot:

client weights

quantization variance

---

## Final Performance

REAL-Prover Pass@k

FATE-M metrics

---

# Constraints

1. No proof-search signal in training.
2. No Pass@k optimization objective.
3. No REAL-Prover calls during training.
4. All adaptive decisions must use:
   - gradients
   - losses
   - quantization statistics
5. All experiments must be reproducible with fixed random seeds.

---

# Expected Outcome

Compared with FedAvg + Static Quantization:

FedQAT-Math V2 should achieve:

- lower communication cost
- lower quantization-induced optimization error
- more stable federated aggregation
- comparable or better Pass@64 after training

without using proof-search information during optimization.