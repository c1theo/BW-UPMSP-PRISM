# BW-UPMSP-PRISM

**BW-UPMSP-PRISM: Exact O(1) Delta Variable Neighborhood Search, Setup-Optimal Cross-Machine Swaps, and 3-Machine Ejection Chains Across All 164 Official Vallada & Ruiz (2011) UPMSP Benchmarks**

Pure clean-room C++20/OpenMP solver (zero external LP/MIP or OR-Tools dependencies) for the Unrelated Parallel Machine Scheduling Problem with Sequence-Dependent Setup Times (`R | s_{ijk} | C_{max}`), evaluated across all **164** complete Replicate-1 factorial grid benchmarks of Vallada & Ruiz (2011, *EJOR*).

## Headline Verified Results (`$0.00` Paid Cloud Spend)
- **Equal-Time 1T Ablation (`656` runs, All `164` instances):** Unanimous `3/3` paired Wilcoxon sweep: `-24.30%` vs `ECT-Setup` (`p = 5.523e-28`), `-3.33%` vs `IG_RelocOnly` (`p = 3.018e-16`), and `-6.09%` vs `LS_NoIG` (`p = 1.277e-17`).
- **Deep 8T Cooperative Scaling (`<= 0.60s` Large):** `-2.29%` over `PRISM_1T` (`84W-78T-2L, p = 6.195e-16`), firing `2,094,354` `N5` 3-Machine Ejection Chain cycles.
- **Post-Hoc vs Published Commercial Gurobi MIP (Fanjul-Peyro et al. 2019, *Computers & OR*):** **`64/64` Small matched/beaten** (`63` ties + `1` strict beat `I_12_4_S_1-99_1`: `120 vs 135`) and **`-6.46%` mean makespan on Large 100** (`62` strict beats, `20` ties, `18` losses at `n/m >= 10`, `p = 1.088e-05`, up to `-33.33%` on `I_200_30_S_1-124_1`).
- **Zero-Shared-Code Certificates:** All `164/164` explicit schedule certificates (`results/certificates/*.upmsp.sol`, `15,576` jobs, `13,353` setups, `0` drift, `15/15` hostile controls rejected) are included verbatim in this repository.

## Quick Reproduction
```bash
python fetch_upmsp_data.py          # Downloads & SHA-256 verifies all 164 Vallada & Ruiz instances
python run_upmsp_suite.py           # Compiles C++20/OpenMP (-Wall -Wextra -Werror), self-tests & runs all 820 solves
python generate_upmsp_report_and_plots.py
python -m pytest -v test_upmsp_op16.py
```

## Artifacts
- Preprint PDF (CC-BY-4.0): `BW_UPMSP_PRISM_PREPRINT.pdf`
- Technical Report & Dashboard: `results/UPMSP_PRISM_REPORT.md`, `results/fig1_upmsp_prism_dashboard.png`
- Verified Schedule Certificates (`164/164`): `results/certificates/*.upmsp.sol`
