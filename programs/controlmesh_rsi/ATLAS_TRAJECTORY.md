# ControlMesh RSI Gym — Atlas & LDT Trajectory

- **Champion Atlas Generation:** `Gen-08` (Crispness `0.9281`, CCR `0.9494`)
- **Champion LDT Generation:** `Gen-06` (`ldt_k4_atlas_whitebox`, H_g Acc `0.9792`, H_0 Anchor Acc `1.0000`)
- **Consecutive Plateaus:** `2`

## Generation-by-Generation Trajectory (CLV-01 Evidence Separated)

| Gen | Strata | Goose Agree | Top L19 Head | CCR (H_g) | VPD/Sham (H_g / H_0) | Decoy False | Holo Cov | Crispness | LDT BB / WB / NoAtlas / K1 (H_g) | LDT H_0 | FA (H_g/Ploy) | GVI Gap | Gate |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|---:|---|
| Gen-01 | `decoy_stressor, blind_spot_refinement` | 1.000 | `H15` | 0.885 | 3.08x / 0.00x | 0 | 0.000 | 0.6035 | 1.000 / 0.975 / 1.000 / 0.975 | 1.000 | 0/0 | -0.1250 | `PROMOTED` |
| Gen-02 | `compositional_multi_invariant, decoy_stressor` | 1.000 | `H15` | 0.667 | 6.03x / 6.47x | 0 | 0.000 | 0.6268 | 0.975 / 1.000 / 0.975 / 0.950 | 1.000 | 0/0 | -0.3000 | `PROMOTED` |
| Gen-03 | `compositional_multi_invariant, blind_spot_refinement` | 1.000 | `H15` | 0.583 | 3.84x / 3.79x | 0 | 0.818 | 0.7070 | 0.950 / 1.000 / 0.975 / 0.975 | 1.000 | 0/0 | +0.3000 | `PROMOTED` |
| Gen-04 | `adversarial_lower_trust, decoy_stressor` | 1.000 | `H15` | 0.693 | 3.28x / 3.90x | 0 | 0.818 | 0.7242 | 1.000 / 0.975 / 1.000 / 1.000 | 1.000 | 0/0 | -0.1000 | `PROMOTED` |
| Gen-05 | `repair_loop_pair, adversarial_lower_trust` | 1.000 | `H15` | 0.828 | 12.98x / 9.55x | 2 | 0.818 | 0.8913 | 0.950 / 0.950 / 1.000 / 0.750 | 1.000 | 0/0 | +0.1500 | `PROMOTED` |
| Gen-06 | `compositional_multi_invariant, repair_loop_pair, adversarial_lower_trust` | 1.000 | `H15` | 0.782 | 6.09x / 7.19x | 0 | 0.818 | 0.8351 | 0.979 / 0.979 / 0.979 / 0.979 | 1.000 | 0/0 | +0.1042 | `PROMOTED` |
| Gen-07 | `compositional_multi_invariant, repair_loop_pair, adversarial_lower_trust` | 1.000 | `H15` | 0.812 | 7.74x / 8.66x | 0 | 0.818 | 0.8892 | 0.979 / 0.938 / 0.979 / 0.979 | 0.990 | 0/0 | +0.2708 | `NEGATIVE_RESULT_FROZEN_CHAMPION` |
| Gen-08 | `veil_invariant_transfer, compositional_multi_invariant, adversarial_lower_trust` | 1.000 | `H15` | 0.949 | 8.06x / 8.96x | 0 | 0.769 | 0.9281 | 0.833 / 0.938 / 0.917 / 0.958 | 0.990 | 1/2 | +0.0208 | `PROMOTED` |
| Gen-09 | `veil_invariant_transfer, compositional_multi_invariant, adversarial_lower_trust` | 1.000 | `H15` | 0.785 | 6.05x / 6.26x | 0 | 0.769 | 0.8144 | 0.875 / 0.896 / 0.833 / 0.854 | 0.969 | 1/1 | +0.0833 | `NEGATIVE_RESULT_FROZEN_CHAMPION` |
| Gen-10 | `veil_invariant_transfer, compositional_multi_invariant, adversarial_lower_trust` | 1.000 | `H15` | 0.781 | 7.55x / 7.76x | 0 | 0.769 | 0.8513 | 0.917 / 0.958 / 0.917 / 0.896 | 1.000 | 1/1 | +0.0000 | `NEGATIVE_RESULT_FROZEN_CHAMPION` |
