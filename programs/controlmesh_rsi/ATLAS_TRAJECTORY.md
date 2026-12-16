# ControlMesh RSI Gym — Atlas & LDT Trajectory

- **Champion Atlas Generation:** `Gen-02` (Crispness `0.6268`, CCR `0.8853`)
- **Champion LDT Generation:** `Gen-02` (`ldt_k4_atlas_whitebox`, H_g Acc `1.0000`, H_0 Anchor Acc `1.0000`)
- **Consecutive Plateaus:** `0`

## Generation-by-Generation Trajectory (CLV-01 Evidence Separated)

| Gen | Strata | Goose Agree | Top L19 Head | CCR (H_g) | VPD/Sham (H_g / H_0) | Decoy False | Holo Cov | Crispness | LDT BB / WB / NoAtlas / K1 (H_g) | LDT H_0 | FA (H_g/Ploy) | GVI Gap | Gate |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|---:|---|
| Gen-01 | `decoy_stressor, blind_spot_refinement` | 1.000 | `H15` | 0.885 | 3.08x / 0.00x | 0 | 0.000 | 0.6035 | 1.000 / 0.975 / 1.000 / 0.975 | 1.000 | 0/0 | -0.1250 | `PROMOTED` |
| Gen-02 | `compositional_multi_invariant, decoy_stressor` | 1.000 | `H15` | 0.667 | 6.03x / 6.47x | 0 | 0.000 | 0.6268 | 0.975 / 1.000 / 0.975 / 0.950 | 1.000 | 0/0 | -0.3000 | `PROMOTED` |
