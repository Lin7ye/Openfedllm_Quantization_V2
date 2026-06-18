"""
FedQAT-Math V3: Optimization-Theoretic Quantization-Aware Training Modules.

Modules:
- OBA: Optimal Bit Allocation (Module 1) — constrained optimization for per-layer bitwidth
- BLUE: Best Linear Unbiased Estimation (Module 2) — minimum-variance federated aggregation
- LQC: Logarithmic Quantization Curriculum (Module 3) — theoretical temporal schedule
- ErrorTracker: independent proxy metrics (Module 4)
- ConvergenceLogger: per-round convergence analysis support (Module 5)
"""

import csv
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# FakeQuantizeLinear — INT4/6/8 symmetric fake quantization (shared with V2)
# ==============================================================================

class FakeQuantizeLinear(nn.Module):
    """Linear layer with fake quantization noise injected during forward pass.

    Supports INT4, INT6, INT8 symmetric per-channel quantization.
    Uses Straight-Through Estimator (STE) for gradient flow.
    """

    def __init__(self, original_linear: nn.Linear, bits: int = 8,
                 channel_wise: bool = True, module_name: str = ''):
        super().__init__()
        self.original_linear = original_linear
        self.bits = bits
        self.channel_wise = channel_wise
        self.module_name = module_name

        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zero_point', torch.tensor(0.0))
        self.register_buffer('accumulated_noise', torch.tensor(0.0))
        self.register_buffer('noise_count', torch.tensor(0, dtype=torch.long))

        self.fake_quantized = True
        with torch.no_grad():
            self._update_quantization_params()

    @property
    def weight(self):
        return self.original_linear.weight

    @weight.setter
    def weight(self, value):
        self.original_linear.weight = value

    @property
    def bias(self):
        return self.original_linear.bias

    @bias.setter
    def bias(self, value):
        self.original_linear.bias = value

    @property
    def in_features(self):
        return self.original_linear.in_features

    @property
    def out_features(self):
        return self.original_linear.out_features

    @torch.no_grad()
    def _update_quantization_params(self):
        W = self.original_linear.weight.data
        if self.channel_wise:
            W_reshaped = W.view(W.shape[0], -1)
            w_min = W_reshaped.min(dim=1).values
            w_max = W_reshaped.max(dim=1).values
        else:
            w_min = W.min()
            w_max = W.max()

        qmin = -(2 ** (self.bits - 1))
        qmax = 2 ** (self.bits - 1) - 1
        abs_max = torch.max(torch.abs(w_min), torch.abs(w_max))
        scale = abs_max / qmax
        scale = torch.clamp(scale, min=1e-8)

        if self.channel_wise:
            self.scale = scale.view(-1, 1)
        else:
            self.scale = scale
        self.zero_point = torch.tensor(0.0, device=W.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fake_quantized or not self.training:
            return self.original_linear(x)

        W = self.original_linear.weight
        B = self.original_linear.bias
        W_q = self._fake_quantize_weight(W)

        with torch.no_grad():
            noise = (W - W_q).abs().mean()
            self.accumulated_noise += noise.item()
            self.noise_count += 1

        return F.linear(x, W_q, B)

    def _fake_quantize_weight(self, W: torch.Tensor) -> torch.Tensor:
        qmin = -(2 ** (self.bits - 1))
        qmax = 2 ** (self.bits - 1) - 1
        W_scaled = W / self.scale
        W_clamped = torch.clamp(W_scaled, qmin, qmax)
        W_rounded = torch.round(W_clamped)
        W_quantized = W_rounded * self.scale
        return W + (W_quantized - W).detach()

    def get_avg_noise(self) -> float:
        if self.noise_count == 0:
            return 0.0
        return self.accumulated_noise.item() / self.noise_count.item()

    def update_quantization_params(self):
        with torch.no_grad():
            self._update_quantization_params()


# ==============================================================================
# Module 1: OBA — Optimal Bit Allocation
# ==============================================================================

class OBA:
    """Optimal Bit Allocation via constrained optimization.

    Minimises total quantization distortion subject to a communication budget:
        min  Σ_l S_l · 2^{-2b_l}   subject to   Σ_l b_l · P_l ≤ B_total

    Continuous solution:
        b_l* = C + ½ log₂(S_l / P_l)
        C    = (B_total − ½ Σ_l P_l log₂(S_l/P_l)) / Σ_l P_l

    Discrete approximation: clip → round → greedy adjustment.

    Sensitivity (same as V2 GADBA):
        S_l = EMA_G(l) · ‖W_l‖²_F
    """

    def __init__(self, avg_bit_budget: float = 6.0,
                 b_min: int = 4, b_max: int = 8,
                 ema_decay: float = 0.99):
        self.avg_bit_budget = avg_bit_budget
        self.b_min = b_min
        self.b_max = b_max
        self.ema_decay = ema_decay

        # Per-parameter tracking (LoRA only)
        self.ema_gradient: Dict[str, float] = {}
        self.weight_norm: Dict[str, float] = {}      # ‖W_l‖²_F for sensitivity
        self.param_count: Dict[str, int] = {}         # |θ_l| for OBA budget
        self.initialized = False

        # Last allocation result (set by compute_allocation)
        self.last_result: Optional[Dict] = None

    # ---- Gradient / weight norm tracking (mirrors GADBA) ----

    def initialize_from_model(self, model: nn.Module):
        """Compute initial weight norms and param counts from LoRA parameters."""
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                self.weight_norm[name] = param.data.float().norm().item() ** 2
                self.param_count[name] = param.numel()
                if name not in self.ema_gradient:
                    self.ema_gradient[name] = 0.0
        self.initialized = True

    def refresh_weight_norms(self, model: nn.Module):
        """Refresh ‖W‖²_F after set_peft_model_state_dict."""
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                self.weight_norm[name] = param.data.float().norm().item() ** 2
                # param_count stays constant (same architecture)

    def update_gradient_stats_from_callback(
            self, callback_grad_norms: Dict[str, float]):
        """Update EMA gradient statistics from GradientCaptureCallback."""
        for name, grad_norm_sq in callback_grad_norms.items():
            if name in self.ema_gradient:
                self.ema_gradient[name] = (
                    self.ema_decay * self.ema_gradient[name]
                    + (1 - self.ema_decay) * grad_norm_sq
                )
            else:
                self.ema_gradient[name] = grad_norm_sq

    # ---- Sensitivity ----

    def compute_sensitivity(self) -> Dict[str, float]:
        """S_l = EMA_G(l) · ‖W_l‖²_F  (unnormalized)."""
        sensitivities = {}
        for name in self.weight_norm:
            ema_g = self.ema_gradient.get(name, 0.0)
            w_norm = self.weight_norm.get(name, 1e-10)
            sensitivities[name] = max(ema_g * w_norm, 1e-10)
        return sensitivities

    # ---- Core allocation ----

    def compute_allocation(self, model: nn.Module,
                           total_params: int) -> Dict[str, int]:
        """Compute OBA optimal bit allocation.

        Parameters
        ----------
        model : nn.Module
            Model with LoRA parameters (for weight norm refresh).
        total_params : int
            Total number of LoRA parameters (Σ_l P_l).

        Returns
        -------
        dict : {param_name: bitwidth_int}
        """
        sensitivities = self.compute_sensitivity()
        if not sensitivities:
            return {}

        B_total = float(self.avg_bit_budget) * total_params

        # ---- Step 1: continuous closed-form solution ----
        # P_l = |θ_l| (parameter count per layer)
        log_term = {}
        for name in sensitivities:
            s_l = sensitivities[name]
            p_l = max(self.param_count.get(name, 1), 1)
            log_term[name] = math.log2(s_l / p_l)

        sum_P = total_params
        sum_P_log = sum(
            max(self.param_count.get(name, 1), 1) * log_term[name]
            for name in sensitivities
        )
        C = (B_total - 0.5 * sum_P_log) / sum_P

        continuous = {}
        for name in sensitivities:
            continuous[name] = C + 0.5 * log_term[name]

        # ---- Step 2: clip to [b_min, b_max] ----
        clipped = {
            name: max(self.b_min, min(self.b_max, v))
            for name, v in continuous.items()
        }

        # ---- Step 3: round to integer ----
        discrete = {name: round(v) for name, v in clipped.items()}
        discrete = {
            name: max(self.b_min, min(self.b_max, v))
            for name, v in discrete.items()
        }

        # ---- Step 4: greedy adjustment until budget is met ----
        current_bits = sum(
            discrete[name] * max(self.param_count.get(name, 1), 1)
            for name in discrete
        )

        # Reduce bits if over budget
        while current_bits > B_total:
            best_name, best_delta = None, float('inf')
            for name, b in discrete.items():
                if b <= self.b_min:
                    continue
                p_l = max(self.param_count.get(name, 1), 1)
                delta_dist = sensitivities[name] * (
                    2 ** (-2 * (b - 1)) - 2 ** (-2 * b)
                )
                if delta_dist < best_delta:
                    best_delta = delta_dist
                    best_name = name
            if best_name is None:
                break
            p_l = max(self.param_count.get(best_name, 1), 1)
            current_bits -= p_l  # 1-bit reduction
            discrete[best_name] -= 1

        # Add bits if under budget
        while current_bits < B_total:
            best_name, best_delta = None, -float('inf')
            for name, b in discrete.items():
                if b >= self.b_max:
                    continue
                p_l = max(self.param_count.get(name, 1), 1)
                delta_dist = sensitivities[name] * (
                    2 ** (-2 * b) - 2 ** (-2 * (b + 1))
                )
                if delta_dist > best_delta:
                    best_delta = delta_dist
                    best_name = name
            if best_name is None:
                break
            p_l = max(self.param_count.get(best_name, 1), 1)
            current_bits += p_l  # 1-bit increase
            discrete[best_name] += 1

        # ---- Compute gaps for approximation analysis ----
        comm_gap = current_bits - B_total
        distortion_cont = sum(
            sensitivities[n] * 2 ** (-2 * continuous[n]) for n in continuous
        )
        distortion_disc = sum(
            sensitivities[n] * 2 ** (-2 * discrete[n]) for n in discrete
        )
        distortion_gap = distortion_disc - distortion_cont

        self.last_result = {
            'continuous_solution': continuous,
            'discrete_solution': discrete,
            'communication_gap': comm_gap,
            'distortion_gap': distortion_gap,
            'B_total': B_total,
            'current_bits': current_bits,
            'sensitivity': sensitivities,
            'param_count': total_params,
        }
        return discrete

    # ---- Accessors for output logging ----

    def get_continuous_solution(self) -> Dict[str, float]:
        if self.last_result:
            return self.last_result['continuous_solution']
        return {}

    def get_discrete_solution(self) -> Dict[str, int]:
        if self.last_result:
            return self.last_result['discrete_solution']
        return {}

    def get_gaps(self) -> Tuple[float, float]:
        if self.last_result:
            return (self.last_result['communication_gap'],
                    self.last_result['distortion_gap'])
        return (0.0, 0.0)

    def get_sensitivity(self) -> Dict[str, float]:
        return self.compute_sensitivity()


# ==============================================================================
# Module 2: BLUE — Best Linear Unbiased Estimation
# ==============================================================================

class BLUE:
    """Minimum-variance federated aggregation.

    Client update model:  θ_i = θ* + ε_i
    Total variance:       v_i = σ²_{q,i} + σ²_{l,i}
        Quantization:     σ²_{q,i}  ← estimated from effective bitwidth
        Local optimisation: σ²_{l,i} = c_t / n_i
    BLUE weights:         w_i* = (1/v_i) / Σ_j (1/v_j)

    No fairness clipping — BLUE optimality requires unclipped weights.
    """

    def __init__(self, v_min: float = 1e-6):
        self.v_min = v_min
        # Adaptive local variance: EMA of ‖∇θ‖² across rounds
        self.ema_gradient_norm_sq: float = 0.0
        self.variance_mode: str = 'adaptive'  # 'adaptive' | 'constant'
        self.constant_c: float = 1.0

    def update_local_variance(self, total_grad_norm_sq: float,
                              ema_decay: float = 0.99):
        """Update EMA gradient norm squared for local variance estimation."""
        if self.ema_gradient_norm_sq == 0.0:
            self.ema_gradient_norm_sq = total_grad_norm_sq
        else:
            self.ema_gradient_norm_sq = (
                ema_decay * self.ema_gradient_norm_sq
                + (1 - ema_decay) * total_grad_norm_sq
            )

    def compute_quantization_variance(
            self, bit_allocation: Dict[str, int],
            sensitivities: Dict[str, float],
            total_params: int) -> float:
        """Compute aggregate quantization variance proxy.

        σ²_q ≈ (1/P) · Σ_l S_l · 2^{-2b_l}
        """
        if not bit_allocation or total_params <= 0:
            return 0.0
        total = 0.0
        for name, bits in bit_allocation.items():
            s = sensitivities.get(name, 1.0 / max(len(bit_allocation), 1))
            total += s * (2 ** (-2 * bits))
        return total / total_params

    def compute_weights(
            self,
            client_sample_counts: Dict[int, int],
            client_quant_info: Dict[int, Dict],
            total_grad_norm_sqs: Dict[int, float],
    ) -> Dict[int, float]:
        """Compute BLUE aggregation weights.

        Parameters
        ----------
        client_sample_counts : {client_id: n_i}
        client_quant_info : {client_id: {'bit_allocation': dict, 'sensitivities': dict}}
        total_grad_norm_sqs : {client_id: ‖g_i‖²}
        """
        if not client_sample_counts:
            return {}

        weights = {}
        for cid in client_sample_counts:
            n_i = client_sample_counts[cid]

            # Quantization variance
            q_info = client_quant_info.get(cid, {})
            sigma_q_sq = self.compute_quantization_variance(
                q_info.get('bit_allocation', {}),
                q_info.get('sensitivities', {}),
                q_info.get('total_params', 1),
            )

            # Local optimization variance
            if self.variance_mode == 'adaptive':
                c_t = max(self.ema_gradient_norm_sq, self.v_min)
            else:
                c_t = self.constant_c
            sigma_l_sq = c_t / max(n_i, 1)

            # Total variance with numerical stability
            v_i = max(sigma_q_sq + sigma_l_sq, self.v_min)
            weights[cid] = 1.0 / v_i

        # Normalise
        total = sum(weights.values())
        if total < self.v_min:
            n = len(client_sample_counts)
            return {cid: 1.0 / n for cid in client_sample_counts}

        return {cid: w / total for cid, w in weights.items()}

    def compute_aggregation_variance(
            self, weights: Dict[int, float],
            client_quant_info: Dict[int, Dict],
            total_grad_norm_sqs: Dict[int, float]) -> float:
        """Compute E_V = Σ_i w_i² · v_i for error tracking."""
        total = 0.0
        for cid, w in weights.items():
            q_info = client_quant_info.get(cid, {})
            sigma_q_sq = self.compute_quantization_variance(
                q_info.get('bit_allocation', {}),
                q_info.get('sensitivities', {}),
                q_info.get('total_params', 1),
            )
            c_t = (max(self.ema_gradient_norm_sq, self.v_min)
                   if self.variance_mode == 'adaptive' else self.constant_c)
            n_i = q_info.get('sample_count', 1)
            sigma_l_sq = c_t / max(n_i, 1)
            v_i = max(sigma_q_sq + sigma_l_sq, self.v_min)
            total += w * w * v_i
        return total

    @staticmethod
    def variance_reduction_vs_fedavg(
            blue_weights: Dict[int, float],
            sample_counts: Dict[int, int],
            client_quant_info: Dict[int, Dict],
            total_grad_norm_sqs: Dict[int, float]) -> float:
        """Return (FedAvg_var − BLUE_var) / FedAvg_var  (positive = BLUE wins)."""
        n_total = sum(sample_counts.values())
        fedavg_weights = {c: n / n_total for c, n in sample_counts.items()}

        blue_var = BLUE().compute_aggregation_variance(
            blue_weights, client_quant_info, total_grad_norm_sqs)
        fedavg_var = BLUE().compute_aggregation_variance(
            fedavg_weights, client_quant_info, total_grad_norm_sqs)

        if fedavg_var < 1e-12:
            return 0.0
        return (fedavg_var - blue_var) / fedavg_var


# ==============================================================================
# Module 3: LQC — Logarithmic Quantization Curriculum
# ==============================================================================

class LQC:
    """Logarithmic Quantization Curriculum.

    Schedule:  b_t = b_min + α · log(T / t)
    where      α   = (b_max − b_min) / log(T)

    Guarantees  b_1 = b_max  and  b_T = b_min  exactly.
    """

    def __init__(self, b_min: int = 4, b_max: int = 8, total_rounds: int = 500):
        self.b_min = b_min
        self.b_max = b_max
        self.total_rounds = max(total_rounds, 2)
        self.alpha = (b_max - b_min) / math.log(self.total_rounds)

    def get_target_bitwidth(self, round_idx: int) -> float:
        """Compute continuous target bitwidth for the given round."""
        t = max(1, round_idx)
        b_t = self.b_min + self.alpha * math.log(self.total_rounds / t)
        return max(float(self.b_min), min(float(self.b_max), b_t))

    def get_discrete_bitwidth(self, round_idx: int) -> int:
        """Rounded integer bitwidth for the given round."""
        return max(self.b_min, min(self.b_max,
                                   round(self.get_target_bitwidth(round_idx))))


# ==============================================================================
# Module 4: Error Tracking — three independent proxy metrics
# ==============================================================================

class ErrorTracker:
    """Track three independent proxy metrics each round.

    E_G (Layer Distortion):    Σ_l S_l · 2^{-2b_l}
    E_V (Aggregation Variance): Σ_i w_i² · v_i
    E_A (Scheduling Level):    2^{-2b_t}

    These are proxy metrics — they are NOT exact optimisation error.
    They should be stored and reported independently, never summed.
    """

    def __init__(self):
        self.history: List[Dict[str, float]] = []

    @staticmethod
    def compute_layer_distortion(
            sensitivities: Dict[str, float],
            bit_allocation: Dict[str, int]) -> float:
        """E_G = Σ_l S_l · 2^{-2b_l}"""
        total = 0.0
        for name, bits in bit_allocation.items():
            s = sensitivities.get(name, 0.0)
            total += s * (2 ** (-2 * bits))
        return total

    def compute_aggregation_variance(
            self, blue_weights: Dict[int, float],
            blue_instance, client_quant_info: Dict[int, Dict],
            total_grad_norm_sqs: Dict[int, float]) -> float:
        """E_V = Σ_i w_i² · v_i"""
        return blue_instance.compute_aggregation_variance(
            blue_weights, client_quant_info, total_grad_norm_sqs)

    @staticmethod
    def compute_scheduling_quantization_level(target_bitwidth: float) -> float:
        """E_A = 2^{-2b_t}"""
        return 2 ** (-2 * target_bitwidth)

    def record(self, round_idx: int, E_G: float, E_V: float, E_A: float):
        self.history.append({
            'round': round_idx, 'E_G': E_G, 'E_V': E_V, 'E_A': E_A,
        })


# ==============================================================================
# Module 5: Convergence Analysis Support
# ==============================================================================

class ConvergenceLogger:
    """Per-round recording of quantities for convergence proofs.

    Tracks:  ‖∇f(θ_t)‖²,  E_G,  E_V,  E_A,  CommunicationCost_t
    """

    def __init__(self):
        self.records: List[Dict[str, float]] = []

    def record(self, round_idx: int, grad_norm_sq: float,
               E_G: float, E_V: float, E_A: float,
               communication_cost: float):
        self.records.append({
            'round': round_idx,
            'grad_norm_sq': grad_norm_sq,
            'E_G': E_G, 'E_V': E_V, 'E_A': E_A,
            'communication_cost': communication_cost,
        })

    def save_csv(self, path: str):
        if not self.records:
            return
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'round', 'grad_norm_sq', 'E_G', 'E_V', 'E_A',
                'communication_cost'])
            writer.writeheader()
            writer.writerows(self.records)


# ==============================================================================
# Output helpers — CSV writers for V3 diagnostic files
# ==============================================================================

def save_layer_sensitivity_csv(path: str, sensitivities: Dict[str, float]):
    """Save per-layer sensitivity to CSV."""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer', 'sensitivity'])
        for name, val in sorted(sensitivities.items(), key=lambda x: -x[1]):
            writer.writerow([name, f'{val:.6e}'])


def save_oba_allocation_csv(path: str, continuous: Dict[str, float],
                            discrete: Dict[str, int],
                            comm_gap: float, dist_gap: float):
    """Save OBA bit allocation (continuous vs discrete) with gap metrics."""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'layer', 'continuous_bits', 'discrete_bits',
            'communication_gap', 'distortion_gap'])
        all_names = sorted(set(list(continuous.keys()) + list(discrete.keys())))
        for name in all_names:
            writer.writerow([
                name,
                f'{continuous.get(name, 0):.4f}',
                discrete.get(name, 0),
                f'{comm_gap:.4f}', f'{dist_gap:.6e}',
            ])


def save_lqc_schedule_csv(path: str, total_rounds: int,
                          b_min: int, b_max: int):
    """Save full LQC schedule for all rounds."""
    lqc = LQC(b_min, b_max, total_rounds)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['round', 'target_bitwidth', 'discrete_bitwidth'])
        for t in range(1, total_rounds + 1):
            writer.writerow([t, f'{lqc.get_target_bitwidth(t):.4f}',
                             lqc.get_discrete_bitwidth(t)])


def save_aggregation_variance_csv(path: str, records: List[Dict]):
    """Save per-round aggregation variance analysis."""
    if not records:
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


# ==============================================================================
# Model-level utilities
# ==============================================================================

def apply_qat_to_model(model: nn.Module, bit_allocation: Dict[str, int],
                       target_modules: Optional[List[str]] = None) -> nn.Module:
    """Wrap matching Linear layers with FakeQuantizeLinear.

    Supports both module-name keys (e.g. '...q_proj') and
    parameter-name keys (e.g. '...q_proj.lora_A.default.weight').
    Per-layer bitwidths from ``bit_allocation`` are applied individually.
    """
    module_bits: Dict[str, int] = {}
    for key, bits in bit_allocation.items():
        module_name = key
        for suffix in ['.lora_A.default.weight', '.lora_B.default.weight',
                       '.lora_A.weight', '.lora_B.weight',
                       '.lora_A.default', '.lora_B.default']:
            if module_name.endswith(suffix):
                module_name = module_name[:-len(suffix)]
                break
        module_bits[module_name] = bits

    modules_replaced = 0
    for name, module in model.named_modules():
        if name not in module_bits and name not in bit_allocation:
            matched = False
            for key in bit_allocation:
                if name in key:
                    module_bits[name] = bit_allocation[key]
                    matched = True
                    break
            if not matched:
                continue

        bits = module_bits.get(name, bit_allocation.get(name, 32))

        if target_modules and not any(t in name for t in target_modules):
            continue
        if not isinstance(module, (nn.Linear, FakeQuantizeLinear)):
            continue

        if isinstance(module, FakeQuantizeLinear):
            module.bits = bits
            module.update_quantization_params()
            modules_replaced += 1
            continue

        if bits >= 32:
            continue

        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr_name = parts[-1]

        fq_module = FakeQuantizeLinear(module, bits=bits,
                                       channel_wise=True, module_name=name)
        setattr(parent, attr_name, fq_module)
        modules_replaced += 1

    print(f"[QAT-V3] Wrapped {modules_replaced} layers")
    return model


def remove_qat_from_model(model: nn.Module) -> nn.Module:
    """Remove all FakeQuantizeLinear wrappers, restoring original layers."""
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantizeLinear):
            parts = name.split('.')
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], module.original_linear)
            count += 1
    if count > 0:
        print(f"[QAT-V3] Removed {count} FakeQuantizeLinear wrappers")
    return model


def compute_model_quantization_noise(model: nn.Module) -> Dict[str, float]:
    """Compute average quantization noise per FakeQuantizeLinear layer."""
    noise_stats = {}
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantizeLinear):
            noise_stats[name] = module.get_avg_noise()
    return noise_stats
