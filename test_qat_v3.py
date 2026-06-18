"""
Unit tests for FedQAT-Math V3 modules.

Tests:
1. FakeQuantizeLinear — INT4/6/8 quantization correctness
2. OBA — Optimal Bit Allocation (continuous + discrete + greedy)
3. BLUE — Minimum-variance aggregation weights
4. LQC — Logarithmic schedule endpoint correctness
5. ErrorTracker — Independent proxy metric computation
6. ConvergenceLogger — CSV output
7. apply/remove_qat_to_model — End-to-end model wrapping
"""

import csv
import math
import os
import tempfile
import unittest

import torch
import torch.nn as nn

from federated_learning.qat_utils_v3 import (
    FakeQuantizeLinear,
    OBA, BLUE, LQC, ErrorTracker, ConvergenceLogger,
    apply_qat_to_model, remove_qat_from_model,
    compute_model_quantization_noise,
    save_layer_sensitivity_csv, save_oba_allocation_csv,
    save_lqc_schedule_csv, save_aggregation_variance_csv,
)


class TestFakeQuantizeLinear(unittest.TestCase):
    """Tests for INT4/6/8 symmetric fake quantization."""

    def _make_layer(self, in_feat=16, out_feat=8, bits=8):
        linear = nn.Linear(in_feat, out_feat, bias=True)
        return FakeQuantizeLinear(linear, bits=bits, channel_wise=True,
                                  module_name='test_layer')

    def test_eval_mode_passthrough(self):
        fq = self._make_layer()
        x = torch.randn(2, 16)
        fq.eval()
        out = fq(x)
        # In eval mode, output should match original linear
        expected = fq.original_linear(x)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

    def test_training_mode_noise(self):
        fq = self._make_layer(bits=4)
        fq.train()
        x = torch.randn(4, 16)
        out = fq(x)
        # Quantized output should differ from original
        original = F_linear(x, fq.original_linear.weight,
                            fq.original_linear.bias)
        # Noise should be non-zero (quantization introduces error)
        self.assertFalse(torch.allclose(out, original, atol=1e-6))

    def test_gradient_flow(self):
        fq = self._make_layer(bits=4)
        fq.train()
        x = torch.randn(2, 16)
        out = fq(x)
        loss = out.sum()
        loss.backward()
        # Gradients should exist
        self.assertIsNotNone(fq.original_linear.weight.grad)

    def test_different_bitwidths(self):
        for bits in [4, 6, 8]:
            fq = self._make_layer(bits=bits)
            fq.train()
            x = torch.randn(2, 16)
            out = fq(x)
            self.assertEqual(out.shape, (2, 8))

    def test_noise_tracking(self):
        fq = self._make_layer(bits=4)
        fq.train()
        x = torch.randn(4, 16)
        for _ in range(5):
            fq(x)
        avg_noise = fq.get_avg_noise()
        self.assertGreater(avg_noise, 0.0)
        self.assertEqual(fq.noise_count.item(), 5)

    def test_proxy_properties(self):
        linear = nn.Linear(16, 8, bias=True)
        fq = FakeQuantizeLinear(linear, bits=8)
        self.assertIs(fq.weight, linear.weight)
        self.assertIs(fq.bias, linear.bias)
        self.assertEqual(fq.in_features, 16)
        self.assertEqual(fq.out_features, 8)


# Need F.linear for test reference
from torch.nn.functional import linear as F_linear


class TestOBA(unittest.TestCase):
    """Tests for Optimal Bit Allocation."""

    def _make_model(self, num_layers=4, in_feat=16, out_feat=16):
        """Create a simple model with LoRA-like parameters."""
        model = nn.ModuleDict({
            'layer_0': nn.ModuleDict({
                'lora_A': nn.Linear(in_feat, 4, bias=False),
                'lora_B': nn.Linear(4, out_feat, bias=False),
            }),
            'layer_1': nn.ModuleDict({
                'lora_A': nn.Linear(in_feat, 4, bias=False),
                'lora_B': nn.Linear(4, out_feat, bias=False),
            }),
            'layer_2': nn.ModuleDict({
                'lora_A': nn.Linear(in_feat, 4, bias=False),
                'lora_B': nn.Linear(4, out_feat, bias=False),
            }),
            'layer_3': nn.ModuleDict({
                'lora_A': nn.Linear(in_feat, 4, bias=False),
                'lora_B': nn.Linear(4, out_feat, bias=False),
            }),
        })
        # Set requires_grad
        for p in model.parameters():
            p.requires_grad = True
        return model

    def test_sensitivity_computation(self):
        model = self._make_model()
        oba = OBA(ema_decay=0.9, avg_bit_budget=6)
        oba.initialize_from_model(model)

        # Without gradient data, EMA_G should be 0 → sensitivity near floor
        sens = oba.compute_sensitivity()
        self.assertEqual(len(sens), 8)  # 4 layers × 2 (lora_A + lora_B)
        for v in sens.values():
            self.assertGreater(v, 0.0)  # floor of 1e-10

    def test_sensitivity_with_gradients(self):
        model = self._make_model()
        oba = OBA(ema_decay=0.9, avg_bit_budget=6)
        oba.initialize_from_model(model)

        # Simulate gradient data
        fake_grads = {name: 1.0 for name in oba.weight_norm}
        oba.update_gradient_stats_from_callback(fake_grads)

        sens = oba.compute_sensitivity()
        # All sensitivities should be positive
        for v in sens.values():
            self.assertGreater(v, 0.0)

    def test_allocation_bounds(self):
        model = self._make_model()
        oba = OBA(avg_bit_budget=6, b_min=4, b_max=8)
        oba.initialize_from_model(model)

        actual_total = sum(oba.param_count.values())
        # With zero gradients, allocation should still respect bounds
        allocation = oba.compute_allocation(model, total_params=actual_total)
        self.assertEqual(len(allocation), 8)
        for bits in allocation.values():
            self.assertGreaterEqual(bits, 4)
            self.assertLessEqual(bits, 8)

    def test_allocation_with_gradient_signal(self):
        model = self._make_model()
        oba = OBA(avg_bit_budget=6, b_min=4, b_max=8)
        oba.initialize_from_model(model)

        # Give some layers much higher gradient signal
        grad_norms = {}
        for i, name in enumerate(oba.weight_norm):
            grad_norms[name] = float(i + 1)  # increasing gradients
        oba.update_gradient_stats_from_callback(grad_norms)

        # Use actual total param count from the model
        actual_total = sum(oba.param_count.values())
        allocation = oba.compute_allocation(model, total_params=actual_total)

        # Budget check: avg bits should be close to avg_bit_budget=6
        total_bits = sum(
            bits * oba.param_count.get(name, 1)
            for name, bits in allocation.items()
        )
        avg_bits = total_bits / actual_total
        # Should be close to 6 (within ±1.5)
        self.assertAlmostEqual(avg_bits, 6.0, delta=1.5)

    def test_continuous_solution(self):
        model = self._make_model()
        oba = OBA(avg_bit_budget=6, b_min=4, b_max=8)
        oba.initialize_from_model(model)

        # Give gradient data
        grad_norms = {name: 1.0 for name in oba.weight_norm}
        oba.update_gradient_stats_from_callback(grad_norms)

        actual_total = sum(oba.param_count.values())
        oba.compute_allocation(model, total_params=actual_total)
        continuous = oba.get_continuous_solution()
        discrete = oba.get_discrete_solution()

        self.assertEqual(len(continuous), 8)
        self.assertEqual(len(discrete), 8)
        # Continuous values should be floats, discrete should be ints
        for v in continuous.values():
            self.assertIsInstance(v, float)
        for v in discrete.values():
            self.assertIsInstance(v, int)

    def test_gaps(self):
        model = self._make_model()
        oba = OBA(avg_bit_budget=6, b_min=4, b_max=8)
        oba.initialize_from_model(model)

        grad_norms = {name: 1.0 for name in oba.weight_norm}
        oba.update_gradient_stats_from_callback(grad_norms)

        actual_total = sum(oba.param_count.values())
        oba.compute_allocation(model, total_params=actual_total)
        comm_gap, dist_gap = oba.get_gaps()
        # Communication gap should be finite
        self.assertIsInstance(comm_gap, float)
        self.assertIsInstance(dist_gap, float)

    def test_weight_norm_refresh(self):
        model = self._make_model()
        oba = OBA(avg_bit_budget=6)
        oba.initialize_from_model(model)

        old_norms = dict(oba.weight_norm)
        # Modify weights
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)
        oba.refresh_weight_norms(model)

        # Norms should have changed
        for name in oba.weight_norm:
            self.assertNotAlmostEqual(
                oba.weight_norm[name], old_norms[name], places=3)


class TestBLUE(unittest.TestCase):
    """Tests for minimum-variance aggregation."""

    def test_uniform_weights(self):
        blue = BLUE()
        sample_counts = {0: 100, 1: 100, 2: 100}
        quant_info = {i: {'bit_allocation': {}, 'sensitivities': {},
                          'total_params': 1, 'sample_count': 100}
                      for i in range(3)}
        grad_sqs = {i: 1.0 for i in range(3)}

        weights = blue.compute_weights(sample_counts, quant_info, grad_sqs)
        # With identical variance, weights should be approximately uniform
        for w in weights.values():
            self.assertAlmostEqual(w, 1.0 / 3, places=2)

    def test_different_sample_counts(self):
        blue = BLUE()
        blue.ema_gradient_norm_sq = 1.0  # set to non-zero so c_t matters
        sample_counts = {0: 200, 1: 100}
        quant_info = {i: {'bit_allocation': {}, 'sensitivities': {},
                          'total_params': 1, 'sample_count': n}
                      for i, n in sample_counts.items()}
        grad_sqs = {0: 1.0, 1: 1.0}

        weights = blue.compute_weights(sample_counts, quant_info, grad_sqs)
        # More samples → lower local variance → higher weight
        self.assertGreater(weights[0], weights[1])

    def test_weight_normalization(self):
        blue = BLUE()
        sample_counts = {0: 50, 1: 100, 2: 200}
        quant_info = {i: {'bit_allocation': {}, 'sensitivities': {},
                          'total_params': 1, 'sample_count': n}
                      for i, n in sample_counts.items()}
        grad_sqs = {0: 2.0, 1: 1.0, 2: 0.5}

        weights = blue.compute_weights(sample_counts, quant_info, grad_sqs)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)

    def test_numerical_stability(self):
        """BLUE should handle near-zero variance gracefully."""
        blue = BLUE(v_min=1e-6)
        sample_counts = {0: 1, 1: 1}
        quant_info = {i: {'bit_allocation': {}, 'sensitivities': {},
                          'total_params': 1, 'sample_count': 1}
                      for i in range(2)}
        grad_sqs = {0: 0.0, 1: 0.0}

        weights = blue.compute_weights(sample_counts, quant_info, grad_sqs)
        # Should not crash, should produce valid weights
        self.assertTrue(all(w >= 0 for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=5)

    def test_quantization_variance(self):
        blue = BLUE()
        bit_alloc = {'layer_0': 8, 'layer_1': 4}
        sensitivities = {'layer_0': 0.5, 'layer_1': 0.5}
        total_params = 100

        var = blue.compute_quantization_variance(
            bit_alloc, sensitivities, total_params)
        # 8-bit layers have lower variance than 4-bit
        expected = (0.5 * 2**(-16) + 0.5 * 2**(-8)) / 100
        self.assertAlmostEqual(var, expected, places=10)

    def test_aggregation_variance(self):
        blue = BLUE()
        weights = {0: 0.6, 1: 0.4}
        quant_info = {
            0: {'bit_allocation': {'l': 8}, 'sensitivities': {'l': 1.0},
                'total_params': 10, 'sample_count': 100},
            1: {'bit_allocation': {'l': 4}, 'sensitivities': {'l': 1.0},
                'total_params': 10, 'sample_count': 100},
        }
        grad_sqs = {0: 1.0, 1: 1.0}

        agg_var = blue.compute_aggregation_variance(
            weights, quant_info, grad_sqs)
        self.assertGreater(agg_var, 0.0)

    def test_local_variance_adaptive(self):
        blue = BLUE()
        blue.variance_mode = 'adaptive'
        blue.update_local_variance(10.0, ema_decay=0.9)
        self.assertAlmostEqual(blue.ema_gradient_norm_sq, 10.0)

        blue.update_local_variance(20.0, ema_decay=0.9)
        expected = 0.9 * 10.0 + 0.1 * 20.0
        self.assertAlmostEqual(blue.ema_gradient_norm_sq, expected)

    def test_variance_reduction_vs_fedavg(self):
        """BLUE should achieve non-negative variance reduction vs FedAvg."""
        sample_counts = {0: 100, 1: 50, 2: 200}
        quant_info = {
            0: {'bit_allocation': {'l': 8}, 'sensitivities': {'l': 1.0},
                'total_params': 10, 'sample_count': 100},
            1: {'bit_allocation': {'l': 4}, 'sensitivities': {'l': 1.0},
                'total_params': 10, 'sample_count': 50},
            2: {'bit_allocation': {'l': 6}, 'sensitivities': {'l': 1.0},
                'total_params': 10, 'sample_count': 200},
        }
        grad_sqs = {0: 1.0, 1: 2.0, 2: 0.5}

        blue = BLUE()
        blue.variance_mode = 'adaptive'
        blue.ema_gradient_norm_sq = 1.0

        weights = blue.compute_weights(sample_counts, quant_info, grad_sqs)
        reduction = BLUE.variance_reduction_vs_fedavg(
            weights, sample_counts, quant_info, grad_sqs)
        self.assertGreaterEqual(reduction, -0.01)  # allow small numerical error


class TestLQC(unittest.TestCase):
    """Tests for logarithmic quantization curriculum."""

    def test_endpoint_b1_equals_bmax(self):
        lqc = LQC(b_min=4, b_max=8, total_rounds=500)
        b1 = lqc.get_target_bitwidth(1)
        self.assertAlmostEqual(b1, 8.0, places=1)

    def test_endpoint_bT_equals_bmin(self):
        lqc = LQC(b_min=4, b_max=8, total_rounds=500)
        bT = lqc.get_target_bitwidth(500)
        self.assertAlmostEqual(bT, 4.0, places=1)

    def test_monotone_decrease(self):
        lqc = LQC(b_min=4, b_max=8, total_rounds=100)
        prev = lqc.get_target_bitwidth(1)
        for t in range(2, 101):
            curr = lqc.get_target_bitwidth(t)
            self.assertLessEqual(curr, prev + 1e-6)
            prev = curr

    def test_discrete_bitwidth_bounds(self):
        lqc = LQC(b_min=4, b_max=8, total_rounds=200)
        for t in range(1, 201):
            d = lqc.get_discrete_bitwidth(t)
            self.assertGreaterEqual(d, 4)
            self.assertLessEqual(d, 8)

    def test_midpoint(self):
        lqc = LQC(b_min=4, b_max=8, total_rounds=100)
        # At round ~50, should be roughly midway
        mid = lqc.get_target_bitwidth(50)
        self.assertGreater(mid, 4.5)
        self.assertLess(mid, 7.5)

    def test_alpha(self):
        lqc = LQC(b_min=4, b_max=8, total_rounds=100)
        expected_alpha = 4.0 / math.log(100)
        self.assertAlmostEqual(lqc.alpha, expected_alpha, places=6)


class TestErrorTracker(unittest.TestCase):
    """Tests for independent proxy metrics."""

    def test_layer_distortion(self):
        tracker = ErrorTracker()
        sensitivities = {'a': 0.6, 'b': 0.4}
        bit_alloc = {'a': 8, 'b': 4}
        E_G = tracker.compute_layer_distortion(sensitivities, bit_alloc)
        expected = 0.6 * 2**(-16) + 0.4 * 2**(-8)
        self.assertAlmostEqual(E_G, expected, places=8)

    def test_scheduling_quantization_level(self):
        E_A = ErrorTracker.compute_scheduling_quantization_level(8.0)
        self.assertAlmostEqual(E_A, 2**(-16), places=8)

        E_A4 = ErrorTracker.compute_scheduling_quantization_level(4.0)
        self.assertAlmostEqual(E_A4, 2**(-8), places=8)

    def test_record(self):
        tracker = ErrorTracker()
        tracker.record(0, E_G=0.1, E_V=0.2, E_A=0.3)
        tracker.record(1, E_G=0.05, E_V=0.1, E_A=0.15)
        self.assertEqual(len(tracker.history), 2)
        self.assertAlmostEqual(tracker.history[0]['E_G'], 0.1)


class TestConvergenceLogger(unittest.TestCase):
    """Tests for convergence analysis CSV output."""

    def test_record_and_save(self):
        logger = ConvergenceLogger()
        logger.record(0, grad_norm_sq=10.0, E_G=0.1, E_V=0.2,
                      E_A=0.3, communication_cost=1000)
        logger.record(1, grad_norm_sq=8.0, E_G=0.08, E_V=0.15,
                      E_A=0.25, communication_cost=1000)

        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            path = f.name
        try:
            logger.save_csv(path)
            with open(path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['round'], '0')
            self.assertAlmostEqual(float(rows[0]['grad_norm_sq']), 10.0)
        finally:
            os.unlink(path)


class TestApplyRemoveQAT(unittest.TestCase):
    """End-to-end apply / forward / backward / remove cycle."""

    def _make_model_with_lora(self):
        """Create a simple model with 'lora_A' and 'lora_B' named children."""
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_A = nn.Linear(16, 16, bias=False)
                self.lora_B = nn.Linear(16, 16, bias=False)

            def forward(self, x):
                return self.lora_B(self.lora_A(x))

        model = SimpleModel()
        for p in model.parameters():
            p.requires_grad = True
        return model

    def test_apply_remove_roundtrip(self):
        model = self._make_model_with_lora()
        allocation = {
            'lora_A': 8,
            'lora_B': 4,
        }
        model = apply_qat_to_model(model, allocation)
        # Forward pass should work
        x = torch.randn(2, 16)
        out = model(x)
        self.assertEqual(out.shape, (2, 16))

        # Remove QAT
        model = remove_qat_from_model(model)
        # Should revert to plain Linear
        self.assertIsInstance(model.lora_A, nn.Linear)
        self.assertIsInstance(model.lora_B, nn.Linear)

    def test_gradient_flow_through_qat(self):
        model = self._make_model_with_lora()
        allocation = {'lora_A': 4, 'lora_B': 4}
        model = apply_qat_to_model(model, allocation)

        x = torch.randn(2, 16)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for p in model.parameters():
            self.assertIsNotNone(p.grad)


class TestSaveCSVHelpers(unittest.TestCase):
    """Tests for CSV output helpers."""

    def test_save_layer_sensitivity_csv(self):
        sens = {'layer_0': 0.5, 'layer_1': 0.3, 'layer_2': 0.2}
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            path = f.name
        try:
            save_layer_sensitivity_csv(path, sens)
            with open(path) as f:
                reader = csv.reader(f)
                header = next(reader)
                rows = list(reader)
            self.assertEqual(header, ['layer', 'sensitivity'])
            self.assertEqual(len(rows), 3)
            # Should be sorted by descending sensitivity
            self.assertEqual(rows[0][0], 'layer_0')
        finally:
            os.unlink(path)

    def test_save_oba_allocation_csv(self):
        cont = {'a': 6.5, 'b': 5.2}
        disc = {'a': 7, 'b': 5}
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            path = f.name
        try:
            save_oba_allocation_csv(path, cont, disc, comm_gap=0.5,
                                   dist_gap=0.01)
            with open(path) as f:
                reader = csv.reader(f)
                header = next(reader)
                rows = list(reader)
            self.assertEqual(len(header), 5)
            self.assertEqual(len(rows), 2)
        finally:
            os.unlink(path)

    def test_save_lqc_schedule_csv(self):
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            path = f.name
        try:
            save_lqc_schedule_csv(path, total_rounds=10, b_min=4, b_max=8)
            with open(path) as f:
                reader = csv.reader(f)
                header = next(reader)
                rows = list(reader)
            self.assertEqual(len(rows), 10)
            # First row should be round 1, near b_max
            self.assertEqual(rows[0][0], '1')
        finally:
            os.unlink(path)


if __name__ == '__main__':
    unittest.main()
