"""
FedQAT-Math V2: Gradient-Aware Quantization-Aware Training Modules.

Modules:
- GADBA: Gradient-Aware Dynamic Bit Allocation (Module A)
- VAFA: Variance-Aware Federated Aggregation (Module B)
- AQC: Adaptive Quantization Curriculum (Module C)
"""

import torch
import torch.nn as nn
import math
from typing import Dict, List, Optional


# ==============================================================================
# 6-bit Fake Quantization Support
# ==============================================================================

class FakeQuantizeLinear(nn.Module):
    """
    Linear layer with fake quantization noise injected during forward pass.
    Supports INT8, INT6, INT4 symmetric quantization.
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


import torch.nn.functional as F


# ==============================================================================
# Module A: GADBA (Gradient-Aware Dynamic Bit Allocation)
# ==============================================================================

class GADBA:
    """
    Gradient-Aware Dynamic Bit Allocation.

    Sensitivity metric:
        S_l = EMA_G_l × WNorm_l

    Where:
        EMA_G_l = EMA of ||g_l||_F^2 (gradient Frobenius norm squared)
        WNorm_l = ||W_l||_F^2 (weight Frobenius norm squared)

    Applies ONLY to LoRA parameters (LoRA_A and LoRA_B).
    """

    def __init__(self, ema_decay: float = 0.9):
        self.ema_decay = ema_decay
        # Per-layer EMA of gradient Frobenius norm squared
        self.ema_gradient: Dict[str, float] = {}
        # Per-layer weight Frobenius norm squared
        self.weight_norm: Dict[str, float] = {}
        # Track whether initialization has happened
        self.initialized = False

    def initialize_from_model(self, model: nn.Module):
        """
        Compute initial weight norms from LoRA parameters.
        Must be called after LoRA is attached to the model.
        """
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Only track LoRA parameters
            if 'lora_A' in name or 'lora_B' in name:
                self.weight_norm[name] = param.data.float().norm().item() ** 2
                if name not in self.ema_gradient:
                    self.ema_gradient[name] = 0.0
        self.initialized = True

    def refresh_weight_norms(self, model: nn.Module):
        """
        Refresh weight Frobenius norms from current model parameters.
        Must be called after set_peft_model_state_dict to track updated weights.
        """
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                self.weight_norm[name] = param.data.float().norm().item() ** 2

    def update_gradient_stats_from_callback(self, callback_grad_norms: Dict[str, float]):
        """
        Update EMA gradient statistics from callback-captured gradient norms.
        This is called after training when param.grad is cleared.

        Args:
            callback_grad_norms: {param_name: ||grad||_F^2} from GradientCaptureCallback
        """
        for name, grad_norm_sq in callback_grad_norms.items():
            if name in self.ema_gradient:
                self.ema_gradient[name] = (
                    self.ema_decay * self.ema_gradient[name]
                    + (1 - self.ema_decay) * grad_norm_sq
                )
            else:
                self.ema_gradient[name] = grad_norm_sq

    def update_gradient_stats(self, model: nn.Module):
        """
        Update EMA gradient statistics after a training step.
        DEPRECATED: Use update_gradient_stats_from_callback instead.
        """
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                if param.grad is not None:
                    grad_norm_sq = param.grad.data.float().norm().item() ** 2
                    if name in self.ema_gradient:
                        self.ema_gradient[name] = (
                            self.ema_decay * self.ema_gradient[name]
                            + (1 - self.ema_decay) * grad_norm_sq
                        )
                    else:
                        self.ema_gradient[name] = grad_norm_sq

    def compute_sensitivity(self) -> Dict[str, float]:
        """
        Compute sensitivity score: S_l = EMA_G_l × WNorm_l.
        Returns normalized scores (sum to 1).
        """
        sensitivities = {}
        for name in self.weight_norm:
            ema_g = self.ema_gradient.get(name, 0.0)
            w_norm = self.weight_norm.get(name, 1e-8)
            sensitivities[name] = ema_g * w_norm

        # Normalize
        total = sum(sensitivities.values())
        if total > 1e-8:
            sensitivities = {k: v / total for k, v in sensitivities.items()}
        return sensitivities

    def allocate_bits(self, sensitivities: Dict[str, float],
                      bit_high: int = 8, bit_mid: int = 6,
                      bit_low: int = 4) -> Dict[str, int]:
        """
        3-tier allocation:
            Top 30% → bit_high (8)
            Middle 40% → bit_mid (6)
            Bottom 30% → bit_low (4)
        """
        sorted_layers = sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
        n = len(sorted_layers)
        top_k = max(1, int(n * 0.3))
        mid_k = max(1, int(n * 0.4))

        allocation = {}
        for i, (name, _) in enumerate(sorted_layers):
            if i < top_k:
                allocation[name] = bit_high
            elif i < top_k + mid_k:
                allocation[name] = bit_mid
            else:
                allocation[name] = bit_low
        return allocation


# ==============================================================================
# Module B: VAFA (Variance-Aware Federated Aggregation)
# ==============================================================================

class VAFA:
    """
    Variance-Aware Federated Aggregation.

    Temperature-smoothed precision weight:
        p_i = exp(τ × b_i)

    Aggregation weight:
        w_i = (n_i × p_i) / Σ_j(n_j × p_j)

    Fairness constraint:
        w_min = 0.05 (clip and renormalize)
    """

    def __init__(self, tau: float = 1.0, w_min: float = 0.05):
        self.tau = tau
        self.w_min = w_min

    def compute_weights(self, client_sample_counts: Dict[int, int],
                        client_bitwidths: Dict[int, float]) -> Dict[int, float]:
        """
        Compute aggregation weights with temperature smoothing and fairness.

        Args:
            client_sample_counts: {client_id: sample_count}
            client_bitwidths: {client_id: average_bitwidth}

        Returns:
            {client_id: aggregation_weight}
        """
        # Temperature-smoothed precision: p_i = exp(tau * b_i)
        precision_weights = {}
        for cid in client_sample_counts:
            b = client_bitwidths.get(cid, 32.0)
            precision_weights[cid] = math.exp(self.tau * b)

        # Raw aggregation weight: w_i = n_i * p_i
        raw_weights = {}
        for cid in client_sample_counts:
            n = client_sample_counts[cid]
            p = precision_weights.get(cid, 1.0)
            raw_weights[cid] = n * p

        # Normalize
        total = sum(raw_weights.values())
        if total < 1e-8:
            n_clients = len(client_sample_counts)
            return {cid: 1.0 / n_clients for cid in client_sample_counts}

        weights = {cid: w / total for cid, w in raw_weights.items()}

        # Fairness constraint: clip w_min and renormalize
        clipped = False
        for cid in weights:
            if weights[cid] < self.w_min:
                weights[cid] = self.w_min
                clipped = True

        if clipped:
            total = sum(weights.values())
            weights = {cid: w / total for cid, w in weights.items()}

        return weights

    def aggregate(self, global_dict: Dict[str, torch.Tensor],
                  local_dict_list: Dict[int, Dict[str, torch.Tensor]],
                  weights: Dict[int, float]) -> Dict[str, torch.Tensor]:
        """
        Weighted aggregation of LoRA parameters.

        Args:
            global_dict: current global LoRA state dict
            local_dict_list: {client_id: local LoRA state dict}
            weights: {client_id: aggregation_weight}

        Returns:
            aggregated global dict
        """
        result = {}
        for key in global_dict:
            result[key] = sum(
                local_dict_list[cid][key] * weights[cid]
                for cid in weights
            )
        return result


# ==============================================================================
# Module C: AQC (Adaptive Quantization Curriculum)
# ==============================================================================

class AQC:
    """
    Adaptive Quantization Curriculum.

    Gradient-driven schedule:
        EMA_g(t) = β × EMA_g(t-1) + (1-β) × ||g(t)||
        r_t = clip(EMA_g(t) / EMA_g(0), 0.1, 1.0)
        b_t = b_min + (b_max - b_min) × r_t²

    Produces a target global bitwidth that modifies GADBA allocation.
    """

    def __init__(self, ema_decay: float = 0.9, b_min: int = 4, b_max: int = 8):
        self.ema_decay = ema_decay
        self.b_min = b_min
        self.b_max = b_max
        self.ema_gradient_norm: float = 0.0
        self.initial_gradient_norm: float = 0.0
        self.initialized = False

    def initialize(self, model: nn.Module):
        """Compute initial gradient norm from LoRA parameters."""
        total_norm = 0.0
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                if param.grad is not None:
                    total_norm += param.grad.data.float().norm().item() ** 2
        total_norm = math.sqrt(total_norm)
        self.ema_gradient_norm = total_norm
        if self.initial_gradient_norm == 0.0:
            self.initial_gradient_norm = total_norm
        self.initialized = True

    def refresh(self, model: nn.Module):
        """
        Refresh gradient norm from current model.
        Must be called after set_peft_model_state_dict to track updated parameters.
        """
        total_norm = 0.0
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                if param.grad is not None:
                    total_norm += param.grad.data.float().norm().item() ** 2
        total_norm = math.sqrt(total_norm)
        if total_norm > 0:
            self.ema_gradient_norm = total_norm
            if self.initial_gradient_norm == 0.0:
                self.initial_gradient_norm = total_norm

    def update(self, model: nn.Module):
        """Update EMA gradient norm after a training step."""
        total_norm = 0.0
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                if param.grad is not None:
                    total_norm += param.grad.data.float().norm().item() ** 2
        total_norm = math.sqrt(total_norm)

        self.ema_gradient_norm = (
            self.ema_decay * self.ema_gradient_norm
            + (1 - self.ema_decay) * total_norm
        )

    def get_target_bitwidth(self) -> float:
        """
        Compute target global bitwidth based on gradient progress.

        Early training (large gradients) → high precision
        Late training (small gradients) → lower precision
        """
        if self.initial_gradient_norm < 1e-8:
            return self.b_min

        ratio = self.ema_gradient_norm / self.initial_gradient_norm
        ratio = max(0.1, min(1.0, ratio))

        b_t = self.b_min + (self.b_max - self.b_min) * ratio ** 2
        return b_t

    def modify_allocation(self, allocation: Dict[str, int],
                          target_bitwidth: float) -> Dict[str, int]:
        """
        Modify GADBA allocation based on AQC target bitwidth.

        Mapping:
            7.0~8.0 → prefer 8-bit
            5.5~7.0 → prefer 6-bit
            4.0~5.5 → prefer 4-bit
        """
        if target_bitwidth >= 7.0:
            preferred = 8
        elif target_bitwidth >= 5.5:
            preferred = 6
        else:
            preferred = 4

        # Shift allocation: if target is higher/lower than current median,
        # adjust the tier boundaries
        current_bits = list(allocation.values())
        current_avg = sum(current_bits) / len(current_bits) if current_bits else 6

        # If target > current average, upgrade some layers
        if preferred > current_avg:
            # Upgrade bottom tier to mid tier
            sorted_layers = sorted(allocation.items(), key=lambda x: x[1])
            n_upgrade = max(1, len(sorted_layers) // 4)
            for i in range(n_upgrade):
                name, bits = sorted_layers[i]
                if bits < preferred:
                    allocation[name] = min(bits + 2, preferred)
        elif preferred < current_avg:
            # Downgrade top tier to mid tier
            sorted_layers = sorted(allocation.items(), key=lambda x: x[1], reverse=True)
            n_downgrade = max(1, len(sorted_layers) // 4)
            for i in range(n_downgrade):
                name, bits = sorted_layers[i]
                if bits > preferred:
                    allocation[name] = max(bits - 2, preferred)

        return allocation


# ==============================================================================
# Model Utilities
# ==============================================================================

def apply_qat_to_model(model: nn.Module, bit_allocation: Dict[str, int],
                       target_modules: Optional[List[str]] = None) -> nn.Module:
    """Wrap model's linear layers with FakeQuantizeLinear.

    Supports both module-name keys (e.g. '...q_proj') and
    parameter-name keys (e.g. '...q_proj.lora_A.default.weight').
    """
    # Build a mapping: module_name -> bits
    # If allocation keys are parameter names, extract module names
    module_bits = {}
    for key, bits in bit_allocation.items():
        # Try to extract module name by removing parameter suffix
        # e.g. "...q_proj.lora_A.default.weight" -> "...q_proj"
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
        # Match by module name or by parameter name
        if name not in module_bits and name not in bit_allocation:
            # Check if any allocation key contains this module name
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

        fq_module = FakeQuantizeLinear(module, bits=bits, channel_wise=True, module_name=name)
        setattr(parent, attr_name, fq_module)
        modules_replaced += 1

    print(f"[QAT-V2] Wrapped {modules_replaced} layers")
    return model


def remove_qat_from_model(model: nn.Module) -> nn.Module:
    """Remove all FakeQuantizeLinear wrappers."""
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
        print(f"[QAT-V2] Removed {count} FakeQuantizeLinear wrappers")
    return model


def compute_model_quantization_noise(model: nn.Module) -> Dict[str, float]:
    """Compute average quantization noise per layer."""
    noise_stats = {}
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantizeLinear):
            noise_stats[name] = module.get_avg_noise()
    return noise_stats
