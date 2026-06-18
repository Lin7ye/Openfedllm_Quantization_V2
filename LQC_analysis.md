# LQC Analysis: Diagnostic Report

## 结论

**LQC 调度曲线正确，但 LQC-only (C5) 失效。LQC 仅在 OBA 启用时生效。**

---

## 证据

### 1. C5 (LQC only) — 失效

| Round | Target | Discrete | Comm (MB) | Eff Bits | E_A |
|-------|--------|----------|-----------|----------|------|
| 0 | 8.00 | 8 | 462.0 | 6.0 | 1.53e-05 |
| 10 | 6.19 | 6 | 462.0 | 6.0 | 1.70e-04 |
| 50 | 5.03 | 5 | 462.0 | 6.0 | 9.15e-04 |
| 100 | 4.52 | 5 | 462.0 | 6.0 | 1.89e-03 |
| 200 | 4.00 | 4 | 462.0 | 6.0 | 3.91e-03 |

- **target_bitwidth**: 8→4，对数衰减 ✅
- **actual_bitwidth**: 恒定 6.0，不变 ❌
- **communication_cost**: 恒定 462 MB，不变 ❌
- **E_A**: 随 target 变化而变化（但反映的是理论值，不是实际值）

**判定: LQC-only 失效。** target_bitwidth 变化但 actual_bitwidth 不变化。

### 2. C7 (Full) — 生效

| Round | Target | Comm (MB) | Eff Bits | E_A |
|-------|--------|-----------|----------|------|
| 0 | 8.00 | 603.2 | 7.5 | 1.53e-05 |
| 50 | 5.03 | 358.4 | 4.5 | 9.15e-04 |
| 100 | 4.52 | 327.0 | 4.1 | 1.89e-03 |
| 200 | 4.00 | 313.4 | 3.9 | 3.91e-03 |

- **target_bitwidth**: 8→4，对数衰减 ✅
- **actual_bitwidth**: 随 target 降低而降低 ✅
- **communication_cost**: 从 603 MB 降至 313 MB ✅

---

## 根因分析: 代码位置

### LQC 如何影响比特宽度

```
main_cen_sft_v3.py:

Line 335-339:
  round_lqc_target = 0.0
  if USE_LQC and lqc is not None:
      round_lqc_target = lqc.get_target_bitwidth(round_idx)
      if oba is not None:          # ← 关键条件
          oba.avg_bit_budget = round_lqc_target   # ← LQC 仅设置 OBA 的预算

Line 394-397 (无 OBA 时的 fallback):
  elif STATIC_BITS is not None:
      for name, param in model.named_parameters():
          if param.requires_grad and ('lora_A' in name or 'lora_B' in name):
              round_bit_allocation[name] = int(round(STATIC_BITS))  # ← 固定 6-bit
```

### 执行路径

```
C5 (B3): USE_OBA=False, USE_LQC=True
  → Line 337: round_lqc_target = lqc.get_target_bitwidth(round_idx)  # 计算目标
  → Line 338: if oba is not None:  # oba is None → 跳过
  → Line 394: elif STATIC_BITS is not None:  # STATIC_BITS=6.0
  → Line 397: round_bit_allocation[name] = 6  # 固定 6-bit，忽略 LQC 目标

C7 (B5): USE_OBA=True, USE_LQC=True
  → Line 337: round_lqc_target = lqc.get_target_bitwidth(round_idx)
  → Line 338: if oba is not None:  # oba 存在
  → Line 339: oba.avg_bit_budget = round_lqc_target  # LQC 目标写入 OBA
  → Line 382: oba.avg_bit_budget = client_budget  # OBA 用 LQC 目标分配每层比特
```

**LQC 本质上是一个预算调度器，它不直接分配比特，而是通过修改 OBA 的 `avg_bit_budget` 来间接控制。没有 OBA，LQC 的调度无法落地。**

---

## 建议

1. **C5 (LQC only) 的结果不可用**: 实际等同于 Static 6-bit，不反映 LQC 效果
2. **如需验证 LQC 单独效果**: 需要修改代码，使 LQC 在无 OBA 时也能直接设置每层比特宽度（将 target_bitwidth 作为全局统一比特宽度应用）
3. **C7 (Full) 正确**: LQC + OBA 组合工作正常，通信从 603 MB 降至 313 MB
