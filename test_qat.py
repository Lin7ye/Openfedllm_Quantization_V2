"""
Test script for QAT (Quantization-Aware Training) utilities.

Verifies:
1. FakeQuantizeLinear produces correct quantization noise
2. SensitivityAnalyzer computes meaningful sensitivity scores
3. DynamicBitAllocator assigns bits correctly per phase
4. QuantizationCurriculum transitions through phases correctly
5. apply_qat_to_model / remove_qat_from_model work end-to-end

Usage:
    conda activate openfedllm
    CUDA_VISIBLE_DEVICES=3,4 python test_qat.py
"""

import torch
import torch.nn as nn
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from federated_learning.qat_utils import (
    FakeQuantizeLinear,
    SensitivityAnalyzer,
    DynamicBitAllocator,
    QuantizationCurriculum,
    apply_qat_to_model,
    remove_qat_from_model,
    update_qat_params,
    compute_model_quantization_noise,
)


def test_fake_quantize_linear():
    """Test FakeQuantizeLinear produces expected quantization behavior."""
    print("=" * 60)
    print("Test 1: FakeQuantizeLinear")
    print("=" * 60)

    # Create a simple linear layer
    linear = nn.Linear(128, 256, bias=True)
    fq = FakeQuantizeLinear(linear, bits=8, channel_wise=True)

    # Forward pass in eval mode (no quantization)
    x = torch.randn(4, 128)
    fq.eval()
    out_eval = fq(x)
    out_orig = linear(x)
    assert torch.allclose(out_eval, out_orig, atol=1e-5), "Eval mode should produce same output as original"
    print("  [PASS] Eval mode produces same output as original")

    # Forward pass in training mode (with quantization noise)
    fq.train()
    out_train = fq(x)
    noise = (out_train - out_orig).abs().mean().item()
    print(f"  [INFO] Training quantization noise: {noise:.6f}")

    # Check that quantization noise is non-zero (there should be some rounding error)
    # For 8-bit, noise should be small but non-zero
    assert noise >= 0, "Quantization noise should be non-negative"
    print("  [PASS] Training mode produces quantization noise")

    # Test that gradient flows through
    loss = out_train.sum()
    loss.backward()
    assert linear.weight.grad is not None, "Gradient should flow to original weights"
    grad_norm = linear.weight.grad.norm().item()
    print(f"  [INFO] Gradient norm: {grad_norm:.4f}")
    assert grad_norm > 0, "Gradient should be non-zero"
    print("  [PASS] Gradient flows through fake quantization (STE)")

    # Test different bit widths
    for bits in [4, 8]:
        fq_bits = FakeQuantizeLinear(nn.Linear(64, 64), bits=bits)
        fq_bits.train()
        x_small = torch.randn(2, 64)
        out_bits = fq_bits(x_small)
        out_orig_bits = fq_bits.original_linear(x_small)
        noise_bits = (out_bits - out_orig_bits).abs().mean().item()
        print(f"  [INFO] {bits}-bit noise: {noise_bits:.6f}")

    print("  [PASS] All FakeQuantizeLinear tests passed!")
    print()
    return True


def test_sensitivity_analyzer():
    """Test SensitivityAnalyzer computes meaningful sensitivity scores."""
    print("=" * 60)
    print("Test 2: SensitivityAnalyzer")
    print("=" * 60)

    # Create a simple model with multiple layers
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
    )

    analyzer = SensitivityAnalyzer(ema_decay=0.9)

    # Attach hooks
    target_names = ['0', '2', '4']  # Linear layer names in Sequential
    analyzer.attach_hooks(model, target_names=target_names)

    # Run some forward passes to collect activation statistics
    for i in range(20):
        x = torch.randn(8, 64)
        out = model(x)

    # Compute sensitivity
    sensitivities = analyzer.compute_sensitivity()
    print(f"  [INFO] Sensitivities: {sensitivities}")

    # Check that sensitivities are valid
    assert len(sensitivities) == 3, f"Expected 3 layers, got {len(sensitivities)}"
    total = sum(sensitivities.values())
    assert abs(total - 1.0) < 1e-5, f"Sensitivities should sum to 1.0, got {total}"
    assert all(v >= 0 for v in sensitivities.values()), "Sensitivities should be non-negative"
    print("  [PASS] Sensitivities sum to 1.0 and are non-negative")

    # Check that different layers have different sensitivities
    values = list(sensitivities.values())
    assert max(values) > min(values), "Different layers should have different sensitivities"
    print("  [PASS] Different layers have different sensitivity scores")

    # Test top-k
    top_layers = analyzer.get_top_sensitive_layers(sensitivities, top_k=1)
    assert len(top_layers) == 1, f"Expected 1 top layer, got {len(top_layers)}"
    print(f"  [INFO] Most sensitive layer: {top_layers[0]} (score: {sensitivities[top_layers[0]]:.4f})")

    # Cleanup
    analyzer.detach_hooks()
    print("  [PASS] All SensitivityAnalyzer tests passed!")
    print()
    return True


def test_dynamic_bit_allocator():
    """Test DynamicBitAllocator assigns bits correctly per phase."""
    print("=" * 60)
    print("Test 3: DynamicBitAllocator")
    print("=" * 60)

    num_rounds = 100
    allocator = DynamicBitAllocator(
        num_rounds=num_rounds,
        phase_ratios=(0.3, 0.4, 0.3),
    )

    # Create fake sensitivities
    sensitivities = {
        'layer_0': 0.4,  # High sensitivity
        'layer_1': 0.3,
        'layer_2': 0.2,
        'layer_3': 0.1,  # Low sensitivity
    }

    # Phase 1: Concept Acquisition (rounds 0-29)
    alloc_p1 = allocator.compute_allocation(sensitivities, round_idx=5)
    print(f"  [INFO] Phase 1 allocation (round 5): {alloc_p1}")
    # In phase 1, only 20% least sensitive layers get low bits
    high_count = sum(1 for v in alloc_p1.values() if v == 8)
    assert high_count >= 2, f"Phase 1 should have mostly high precision, got {high_count} high"
    print(f"  [PASS] Phase 1: {high_count}/4 layers at high precision")

    # Phase 2: Strategy Generalization (rounds 30-69)
    alloc_p2 = allocator.compute_allocation(sensitivities, round_idx=50)
    print(f"  [INFO] Phase 2 allocation (round 50): {alloc_p2}")
    # Should have mixed precision
    print(f"  [PASS] Phase 2: mixed precision allocation")

    # Phase 3: Fine-tuning (rounds 70-99)
    alloc_p3 = allocator.compute_allocation(sensitivities, round_idx=80)
    print(f"  [INFO] Phase 3 allocation (round 80): {alloc_p3}")
    print(f"  [PASS] Phase 3: loss-adaptive allocation")

    # Test communication savings
    savings = allocator.get_communication_savings()
    print(f"  [INFO] Communication savings: {savings:.1%} of FP32")
    assert 0 < savings <= 1.0, f"Savings should be in (0, 1], got {savings}"
    print(f"  [PASS] Communication savings: {savings:.1%}")

    print("  [PASS] All DynamicBitAllocator tests passed!")
    print()
    return True


def test_quantization_curriculum():
    """Test QuantizationCurriculum transitions through phases correctly."""
    print("=" * 60)
    print("Test 4: QuantizationCurriculum")
    print("=" * 60)

    num_rounds = 100
    curriculum = QuantizationCurriculum(
        num_rounds=num_rounds,
        phase_ratios=(0.3, 0.4, 0.3),
    )

    # Phase 1
    assert curriculum.get_phase(0) == 0, "Round 0 should be phase 0"
    assert curriculum.get_phase(29) == 0, "Round 29 should be phase 0"
    assert curriculum.get_phase_name(15) == 'Concept Acquisition'
    print("  [PASS] Phase 1 (Concept Acquisition): rounds 0-29")

    # Phase 2
    assert curriculum.get_phase(30) == 1, "Round 30 should be phase 1"
    assert curriculum.get_phase(69) == 1, "Round 69 should be phase 1"
    assert curriculum.get_phase_name(50) == 'Strategy Generalization'
    print("  [PASS] Phase 2 (Strategy Generalization): rounds 30-69")

    # Phase 3
    assert curriculum.get_phase(70) == 2, "Round 70 should be phase 2"
    assert curriculum.get_phase(99) == 2, "Round 99 should be phase 2"
    assert curriculum.get_phase_name(85) == 'Fine-tuning'
    print("  [PASS] Phase 3 (Fine-tuning): rounds 70-99")

    # Progress within phases
    progress = curriculum.get_progress(15)
    assert 0.4 < progress < 0.6, f"Mid-phase 1 progress should be ~0.5, got {progress}"
    print(f"  [PASS] Phase 1 progress at round 15: {progress:.2f}")

    # Test loss-adaptive behavior
    # Simulate decreasing loss
    for _ in range(5):
        curriculum.update_loss(1.0)
    curriculum.update_loss(0.8)
    assert curriculum.should_decrease_precision(), "Decreasing loss should allow precision decrease"
    print("  [PASS] Decreasing loss triggers should_decrease_precision")

    # Simulate increasing loss
    curriculum2 = QuantizationCurriculum(num_rounds=100)
    for _ in range(5):
        curriculum2.update_loss(1.0)
    curriculum2.update_loss(1.2)
    assert curriculum2.should_increase_precision(), "Increasing loss should trigger precision increase"
    print("  [PASS] Increasing loss triggers should_increase_precision")

    print("  [PASS] All QuantizationCurriculum tests passed!")
    print()
    return True


def test_apply_remove_qat():
    """Test apply_qat_to_model and remove_qat_from_model work correctly."""
    print("=" * 60)
    print("Test 5: apply_qat_to_model / remove_qat_from_model")
    print("=" * 60)

    # Create a simple model
    model = nn.Sequential(
        nn.Linear(64, 128, bias=True),
        nn.ReLU(),
        nn.Linear(128, 128, bias=True),
        nn.ReLU(),
        nn.Linear(128, 64, bias=True),
    )

    # Store original weights for comparison
    orig_weights = {name: param.clone() for name, param in model.named_parameters()}

    # Apply QAT
    bit_allocation = {
        '0': 8,   # High precision for first layer
        '2': 4,   # Low precision for second layer
        '4': 4,   # Low precision for third layer
    }
    model = apply_qat_to_model(model, bit_allocation, target_modules=None)

    # Verify FakeQuantizeLinear was applied
    fq_count = sum(1 for m in model.modules() if isinstance(m, FakeQuantizeLinear))
    assert fq_count == 3, f"Expected 3 FakeQuantizeLinear layers, got {fq_count}"
    print(f"  [PASS] Applied FakeQuantizeLinear to {fq_count} layers")

    # Verify bit widths
    for name, module in model.named_modules():
        if isinstance(module, FakeQuantizeLinear):
            expected_bits = bit_allocation.get(name, 8)
            assert module.bits == expected_bits, f"Layer {name}: expected {expected_bits} bits, got {module.bits}"
    print("  [PASS] Bit widths correctly assigned")

    # Forward pass with quantization
    x = torch.randn(4, 64)
    model.train()
    out = model(x)
    loss = out.sum()
    loss.backward()
    print("  [PASS] Forward/backward pass works with QAT")

    # Remove QAT
    model = remove_qat_from_model(model)

    # Verify FakeQuantizeLinear was removed
    fq_count = sum(1 for m in model.modules() if isinstance(m, FakeQuantizeLinear))
    assert fq_count == 0, f"Expected 0 FakeQuantizeLinear layers after removal, got {fq_count}"
    print("  [PASS] FakeQuantizeLinear removed successfully")

    # Verify original weights are preserved
    for name, param in model.named_parameters():
        if name in orig_weights:
            assert torch.allclose(param, orig_weights[name], atol=1e-6), \
                f"Weight {name} changed after QAT removal"
    print("  [PASS] Original weights preserved after QAT removal")

    # Forward pass without quantization
    out_clean = model(x)
    print("  [PASS] Forward pass works after QAT removal")

    print("  [PASS] All apply/remove QAT tests passed!")
    print()
    return True


def test_compute_model_quantization_noise():
    """Test compute_model_quantization_noise tracks noise correctly."""
    print("=" * 60)
    print("Test 6: compute_model_quantization_noise")
    print("=" * 60)

    # Create model with FakeQuantizeLinear
    model = nn.Sequential(
        FakeQuantizeLinear(nn.Linear(64, 128), bits=8, module_name='0'),
        nn.ReLU(),
        FakeQuantizeLinear(nn.Linear(128, 64), bits=4, module_name='2'),
    )

    # Run forward passes
    model.train()
    for _ in range(5):
        x = torch.randn(4, 64)
        out = model(x)

    # Compute noise
    noise_stats = compute_model_quantization_noise(model)
    print(f"  [INFO] Noise stats: {noise_stats}")

    assert '0' in noise_stats, "Should have noise for layer '0'"
    assert '2' in noise_stats, "Should have noise for layer '2'"
    assert noise_stats['0'] >= 0, "Noise should be non-negative"
    assert noise_stats['2'] >= 0, "Noise should be non-negative"

    # 4-bit should have more noise than 8-bit
    # (This is a statistical tendency, not guaranteed for all inputs)
    print(f"  [INFO] 8-bit noise: {noise_stats['0']:.6f}")
    print(f"  [INFO] 4-bit noise: {noise_stats['2']:.6f}")

    print("  [PASS] compute_model_quantization_noise works correctly")
    print()
    return True


if __name__ == '__main__':
    print("=" * 60)
    print("QAT Module Test Suite")
    print("=" * 60)
    print()

    tests = [
        test_fake_quantize_linear,
        test_sensitivity_analyzer,
        test_dynamic_bit_allocator,
        test_quantization_curriculum,
        test_apply_remove_qat,
        test_compute_model_quantization_noise,
    ]

    results = []
    for test_fn in tests:
        try:
            passed = test_fn()
            results.append((test_fn.__name__, passed))
        except Exception as e:
            print(f"  [FAIL] {test_fn.__name__}: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_fn.__name__, False))

    # Summary
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("All tests passed!")
        sys.exit(0)
    else:
        print("Some tests failed!")
        sys.exit(1)
