"""
Quantization-Aware Training (QAT) Utilities for Federated LLM Fine-tuning.

Provides:
- FakeQuantizeLinear: pseudo-quantization wrapper with STE
- SensitivityAnalyzer: per-layer quantization sensitivity profiling
- DynamicBitAllocator: adaptive bit-width allocation across FL rounds
- QuantizationCurriculum: training-stage adaptive precision scheduling
- apply_qat_to_model / remove_qat_from_model: model-level utilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from typing import Dict, List, Optional, Tuple
from collections import OrderedDict


# ==============================================================================
# Core: FakeQuantizeLinear
# ==============================================================================

class FakeQuantizeLinear(nn.Module):
    """
    Linear layer with fake quantization noise injected during forward pass.
    Actual weights remain in full precision; quantization noise acts as
    regularization during QAT training.

    Supports INT8 symmetric quantization with per-tensor or per-channel granularity.
    """

    def __init__(
        self,
        original_linear: nn.Linear,
        bits: int = 8,
        channel_wise: bool = True,
        round_mode: str = 'nearest',
        module_name: str = '',
    ):
        super().__init__()
        self.original_linear = original_linear
        self.bits = bits
        self.channel_wise = channel_wise
        self.round_mode = round_mode
        self.module_name = module_name

        # Quantization state
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zero_point', torch.tensor(0.0))
        self.register_buffer('num_channels', torch.tensor(
            original_linear.out_features if channel_wise else 1
        ))

        # Noise tracking for monitoring
        self.register_buffer('accumulated_noise', torch.tensor(0.0))
        self.register_buffer('noise_count', torch.tensor(0, dtype=torch.long))

        # Fake quantization (no real storage change)
        self.fake_quantized = True

        # Initialize quantization parameters from current weights
        with torch.no_grad():
            self._update_quantization_params()

    # Proxy properties so that LoRA and other wrappers can access weight/bias/dtype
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
        """Recalculate scale and zero_point from current weights."""
        W = self.original_linear.weight.data
        if self.channel_wise:
            # Per-channel: quantize each output channel independently
            W_reshaped = W.view(W.shape[0], -1)
            w_min = W_reshaped.min(dim=1).values
            w_max = W_reshaped.max(dim=1).values
        else:
            # Per-tensor
            w_min = W.min()
            w_max = W.max()

        qmin = -(2 ** (self.bits - 1))
        qmax = 2 ** (self.bits - 1) - 1

        # Symmetric quantization: scale = max(|w_min|, |w_max|) / qmax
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

        # Fake quantize weights
        W_q = self._fake_quantize_weight(W)

        # Track quantization noise
        with torch.no_grad():
            noise = (W - W_q).abs().mean()
            self.accumulated_noise += noise.item()
            self.noise_count += 1

        # Compute output with quantized weights
        output = F.linear(x, W_q, B)
        return output

    def _fake_quantize_weight(self, W: torch.Tensor) -> torch.Tensor:
        """
        Apply fake quantization to weights with Straight-Through Estimator (STE).
        Forward: real quantization (simulates low-precision inference)
        Backward: gradient passes through unchanged (STE)
        """
        qmin = -(2 ** (self.bits - 1))
        qmax = 2 ** (self.bits - 1) - 1

        # Scale to quantization range
        W_scaled = W / self.scale

        # Clamp to integer range
        W_clamped = torch.clamp(W_scaled, qmin, qmax)

        # Round to nearest integer (simulate rounding in real quantization)
        if self.round_mode == 'nearest':
            W_rounded = torch.round(W_clamped)
        elif self.round_mode == 'floor':
            W_rounded = torch.floor(W_clamped)
        else:
            W_rounded = torch.round(W_clamped)

        # Scale back to original range
        W_quantized = W_rounded * self.scale

        # STE: pass gradients through unchanged
        W_output = W + (W_quantized - W).detach()
        return W_output

    def get_avg_noise(self) -> float:
        """Return average accumulated quantization noise per update."""
        if self.noise_count == 0:
            return 0.0
        return self.accumulated_noise.item() / self.noise_count.item()

    def reset_noise_stats(self):
        """Reset noise tracking statistics."""
        self.accumulated_noise.zero_()
        self.noise_count.zero_()

    def update_quantization_params(self):
        """Recalculate quantization params (call after weight updates)."""
        with torch.no_grad():
            self._update_quantization_params()


# ==============================================================================
# Sensitivity Analyzer
# ==============================================================================

class SensitivityAnalyzer:
    """
    Compute per-layer quantization sensitivity using weight and activation statistics.

    Sensitivity metric (gradient-free, numerically stable):
        S(l) = ||w_l||_1 * E[|a_l|] / (||w_l||_2 + ε)

    Where:
        - w_l: weight tensor of layer l
        - a_l: activation output of layer l

    Higher S(l) = more sensitive to quantization = should get higher bit-width.

    This metric captures:
    - Large weights (||w_l||_1) are more affected by quantization
    - High activations (E[|a_l|]) amplify quantization errors
    - Normalization by L2 norm accounts for layer width
    """

    def __init__(self, ema_decay: float = 0.99):
        self.ema_decay = ema_decay
        self.activation_stats: Dict[str, float] = {}
        self.weight_norms_l1: Dict[str, float] = {}
        self.weight_norms_l2: Dict[str, float] = {}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._tracking_active = False

    def attach_hooks(self, model: nn.Module, target_names: Optional[List[str]] = None):
        """
        Attach forward hooks to track activation statistics.

        Args:
            model: the model to track
            target_names: optional list of module names to track. If None, tracks all
                         Linear layers.
        """
        self._tracking_active = True

        for name, module in model.named_modules():
            if target_names is not None and not any(t in name for t in target_names):
                continue
            if not isinstance(module, (nn.Linear, FakeQuantizeLinear)):
                continue

            # Compute weight norms once (L1 and L2)
            if isinstance(module, FakeQuantizeLinear):
                weight = module.original_linear.weight.data
            else:
                weight = module.weight.data
            self.weight_norms_l1[name] = weight.abs().sum().item()
            self.weight_norms_l2[name] = weight.norm().item()

            # Forward hook: capture activation magnitude
            def act_hook(module, input, output, name=name):
                if not self._tracking_active:
                    return
                if isinstance(output, torch.Tensor):
                    act_mean = output.detach().abs().mean().item()
                elif isinstance(output, tuple) and len(output) > 0:
                    act_mean = output[0].detach().abs().mean().item()
                else:
                    return
                # Check for NaN/Inf
                if not (act_mean == act_mean) or act_mean == float('inf'):
                    return
                if name in self.activation_stats:
                    self.activation_stats[name] = (
                        self.ema_decay * self.activation_stats[name]
                        + (1 - self.ema_decay) * act_mean
                    )
                else:
                    self.activation_stats[name] = act_mean

            h = module.register_forward_hook(act_hook)
            self._hooks.append(h)

    def detach_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._tracking_active = False

    def compute_sensitivity(self, eps: float = 1e-8) -> Dict[str, float]:
        """
        Compute normalized sensitivity scores for all tracked layers.

        Returns:
            Dict mapping layer name -> sensitivity score in [0, 1], summing to 1.
        """
        sensitivities = {}
        for name in self.weight_norms_l1:
            w_l1 = self.weight_norms_l1.get(name, eps)
            w_l2 = self.weight_norms_l2.get(name, eps)
            act_stat = self.activation_stats.get(name, 1.0)

            # Sensitivity = L1_norm * activation_magnitude / (L2_norm + eps)
            sens = w_l1 * act_stat / (w_l2 + eps)
            sensitivities[name] = max(sens, 0.0)

        # Normalize to sum to 1
        total = sum(sensitivities.values())
        if total > eps:
            sensitivities = {k: v / total for k, v in sensitivities.items()}
        else:
            # Fallback: uniform sensitivity
            n = len(sensitivities)
            if n > 0:
                sensitivities = {k: 1.0 / n for k in sensitivities}

        return sensitivities

    def get_top_sensitive_layers(
        self, sensitivities: Dict[str, float], top_k: int
    ) -> List[str]:
        """Return the names of the top-k most sensitive layers."""
        sorted_layers = sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
        return [name for name, _ in sorted_layers[:top_k]]


# ==============================================================================
# Dynamic Bit Allocator
# ==============================================================================

class DynamicBitAllocator:
    """
    Adaptive bit-width allocation that adjusts per-layer precision based on:
    1. Layer sensitivity (from SensitivityAnalyzer)
    2. Training phase (from QuantizationCurriculum)
    3. Loss trajectory feedback

    Maintains allocation history for analysis and visualization.
    """

    def __init__(
        self,
        num_rounds: int,
        phase_ratios: Tuple[float, float, float] = (0.3, 0.4, 0.3),
    ):
        self.num_rounds = num_rounds
        self.phase_ratios = phase_ratios

        # Phase boundaries
        self.phase1_end = int(num_rounds * phase_ratios[0])
        self.phase2_end = int(num_rounds * (phase_ratios[0] + phase_ratios[1]))

        # Default bit configurations
        self.default_bits = {
            'high': 8,      # Sensitive layers
            'mid': 4,       # Medium sensitivity
            'low': 4,       # Low sensitivity (NF4)
        }

        # Allocation history for analysis
        self.allocation_history: List[Dict[str, int]] = []
        self.sensitivity_history: List[Dict[str, float]] = []

        # Curriculum
        self.curriculum = QuantizationCurriculum(
            num_rounds=num_rounds,
            phase_ratios=phase_ratios,
        )

    def compute_allocation(
        self,
        sensitivities: Dict[str, float],
        round_idx: int,
        current_loss: Optional[float] = None,
        prev_loss: Optional[float] = None,
    ) -> Dict[str, int]:
        """
        Determine bit-width for each layer based on current round and sensitivity.

        Strategy per phase:
        - Phase 1 (concept acquisition): High precision everywhere; only lowest
          sensitivity layers get mild quantization (4-bit).
        - Phase 2 (strategy generalization): Progressive mixed-precision allocation
          based on sensitivity ranking.
        - Phase 3 (fine-tuning): Loss-adaptive; if loss is decreasing, maintain
          current allocation; if plateauing, increase compression; if rising,
          reduce compression.

        Args:
            sensitivities: normalized sensitivity scores {layer_name: score}
            round_idx: current FL round index
            current_loss: current training loss (for Phase 3 adaptation)
            prev_loss: previous training loss (for Phase 3 adaptation)

        Returns:
            Dict mapping layer name -> bit width
        """
        if not sensitivities:
            return {}

        sorted_layers = sorted(
            sensitivities.items(), key=lambda x: x[1], reverse=True
        )
        n_layers = len(sorted_layers)

        allocation = {}

        # ---- Phase 1: Concept Acquisition (high precision) ----
        if round_idx < self.phase1_end:
            # Only quantize the 20% least sensitive layers with 4-bit
            cutoff = max(1, int(n_layers * 0.2))
            for i, (name, _) in enumerate(sorted_layers):
                if i < cutoff:
                    allocation[name] = self.default_bits['low']
                else:
                    allocation[name] = self.default_bits['high']

        # ---- Phase 2: Strategy Generalization (sensitivity-based) ----
        elif round_idx < self.phase2_end:
            # Progressively increase quantization as phase advances
            phase_progress = (round_idx - self.phase1_end) / max(
                1, self.phase2_end - self.phase1_end
            )

            # Thresholds shift with phase progress:
            # early phase2: more layers stay at high precision
            # late phase2: more layers shift to mid/low precision
            high_threshold = 0.6 - 0.3 * phase_progress  # 0.6 -> 0.3
            low_threshold = 0.2 - 0.1 * phase_progress    # 0.2 -> 0.1

            for name, score in sorted_layers:
                if score > high_threshold:
                    allocation[name] = self.default_bits['high']
                elif score > low_threshold:
                    allocation[name] = self.default_bits['mid']
                else:
                    allocation[name] = self.default_bits['low']

        # ---- Phase 3: Fine-tuning (loss-adaptive) ----
        else:
            # Default allocation based on sensitivity
            for i, (name, score) in enumerate(sorted_layers):
                if i < n_layers // 3:
                    allocation[name] = self.default_bits['high']
                elif i < 2 * n_layers // 3:
                    allocation[name] = self.default_bits['mid']
                else:
                    allocation[name] = self.default_bits['low']

            # Loss-adaptive adjustment
            if current_loss is not None and prev_loss is not None:
                loss_change = (prev_loss - current_loss) / max(abs(prev_loss), 1e-8)

                if loss_change < -0.01:
                    # Loss still decreasing significantly: can compress more
                    for name in allocation:
                        if allocation[name] == self.default_bits['high']:
                            allocation[name] = self.default_bits['mid']
                elif loss_change > 0.01:
                    # Loss increasing: reduce quantization
                    for name in allocation:
                        if allocation[name] == self.default_bits['low']:
                            allocation[name] = self.default_bits['mid']
                # If loss plateauing (|loss_change| <= 0.01): keep current

        # Record allocation
        self.allocation_history.append(allocation.copy())
        self.sensitivity_history.append(sensitivities.copy())

        return allocation

    def get_communication_savings(self) -> float:
        """
        Estimate average communication savings compared to FP32.
        Returns ratio of bits_used / bits_fp32 (lower = more savings).
        """
        if not self.allocation_history:
            return 1.0

        total_bits = 0
        total_params = 0
        for alloc in self.allocation_history:
            for name, bits in alloc.items():
                total_bits += bits
                total_params += 1

        avg_bits = total_bits / max(total_params, 1)
        return avg_bits / 32.0  # ratio vs FP32


# ==============================================================================
# Quantization Curriculum
# ==============================================================================

class QuantizationCurriculum:
    """
    Three-phase training curriculum for QAT:
      Phase 1 (Concept Acquisition): Minimal quantization, focus on learning
      Phase 2 (Strategy Generalization): Progressive mixed-precision
      Phase 3 (Fine-tuning): Loss-adaptive precision adjustment
    """

    def __init__(
        self,
        num_rounds: int,
        phase_ratios: Tuple[float, float, float] = (0.3, 0.4, 0.3),
    ):
        self.num_rounds = num_rounds
        self.phase_ratios = phase_ratios

        self.phase1_end = int(num_rounds * phase_ratios[0])
        self.phase2_end = int(num_rounds * (phase_ratios[0] + phase_ratios[1]))

        self.loss_history: List[float] = []
        self.current_phase = 0

    def get_phase(self, round_idx: int) -> int:
        """Return current phase (0, 1, or 2) for given round."""
        if round_idx < self.phase1_end:
            return 0
        elif round_idx < self.phase2_end:
            return 1
        else:
            return 2

    def get_phase_name(self, round_idx: int) -> str:
        """Return human-readable phase name."""
        phase = self.get_phase(round_idx)
        names = ['Concept Acquisition', 'Strategy Generalization', 'Fine-tuning']
        return names[phase]

    def get_progress(self, round_idx: int) -> float:
        """Return progress within current phase [0, 1]."""
        phase = self.get_phase(round_idx)
        if phase == 0:
            return round_idx / max(1, self.phase1_end)
        elif phase == 1:
            return (round_idx - self.phase1_end) / max(1, self.phase2_end - self.phase1_end)
        else:
            return (round_idx - self.phase2_end) / max(1, self.num_rounds - self.phase2_end)

    def update_loss(self, loss: float):
        """Record loss for adaptive scheduling."""
        self.loss_history.append(loss)

    def should_increase_precision(self) -> bool:
        """
        Check if precision should be increased based on loss trajectory.
        Returns True if loss is increasing (quantization may be hurting).
        """
        if len(self.loss_history) < 3:
            return False
        recent = self.loss_history[-3:]
        return recent[-1] > recent[0] * 1.05  # 5% increase

    def should_decrease_precision(self) -> bool:
        """
        Check if precision can be decreased based on loss trajectory.
        Returns True if loss is decreasing steadily (model is robust).
        """
        if len(self.loss_history) < 3:
            return False
        recent = self.loss_history[-3:]
        return recent[-1] < recent[0] * 0.95  # 5% decrease


# ==============================================================================
# Model-level Utilities
# ==============================================================================

def apply_qat_to_model(
    model: nn.Module,
    bit_allocation: Dict[str, int],
    target_modules: Optional[List[str]] = None,
) -> nn.Module:
    """
    Wrap model's linear layers with FakeQuantizeLinear according to bit allocation.

    Args:
        model: the model to wrap (typically a PeftModel or base model)
        bit_allocation: {layer_name: bit_width} mapping
        target_modules: optional filter; only wrap layers whose name contains
                       one of these substrings

    Returns:
        The model with FakeQuantizeLinear wrappers applied in-place
    """
    if not bit_allocation:
        return model

    modules_replaced = 0
    for name, module in model.named_modules():
        # Check if this module should be quantized
        if name not in bit_allocation:
            continue

        # Check if it's a target module type
        if target_modules is not None:
            if not any(t in name for t in target_modules):
                continue

        if not isinstance(module, (nn.Linear, FakeQuantizeLinear)):
            continue

        # Skip if already wrapped
        if isinstance(module, FakeQuantizeLinear):
            # Just update bit width
            module.bits = bit_allocation[name]
            module.update_quantization_params()
            modules_replaced += 1
            continue

        bits = bit_allocation[name]
        if bits >= 32:
            continue  # No quantization needed

        # Get parent module and attribute name
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr_name = parts[-1]

        # Create fake quantized wrapper
        fq_module = FakeQuantizeLinear(
            original_linear=module,
            bits=bits,
            channel_wise=True,
            module_name=name,
        )

        # Replace in model
        setattr(parent, attr_name, fq_module)
        modules_replaced += 1

    print(f"[QAT] Wrapped {modules_replaced} layers with FakeQuantizeLinear")
    return model


def remove_qat_from_model(model: nn.Module) -> nn.Module:
    """
    Remove all FakeQuantizeLinear wrappers, restoring original nn.Linear layers.

    Returns:
        The model with original layers restored
    """
    modules_removed = 0
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantizeLinear):
            parts = name.split('.')
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            attr_name = parts[-1]
            setattr(parent, attr_name, module.original_linear)
            modules_removed += 1

    if modules_removed > 0:
        print(f"[QAT] Removed FakeQuantizeLinear from {modules_removed} layers")
    return model


def update_qat_params(model: nn.Module):
    """
    Update quantization parameters for all FakeQuantizeLinear layers.
    Call this after weight updates to recalculate scale/zero_point.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, FakeQuantizeLinear):
            module.update_quantization_params()
            count += 1
    return count


def compute_model_quantization_noise(model: nn.Module) -> Dict[str, float]:
    """
    Compute average quantization noise per layer from FakeQuantizeLinear modules.

    Returns:
        Dict mapping layer name -> average noise magnitude
    """
    noise_stats = {}
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantizeLinear):
            noise_stats[name] = module.get_avg_noise()
    return noise_stats
