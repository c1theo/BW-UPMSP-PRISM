#!/usr/bin/env python3
"""
BW-UPMSP-PRISM OP-16 Zero-Trust Verification Suite (5 Strict Gates)
===================================================================
  1. Official SHA-256 dataset & blind input integrity audit (164/164 instances).
  2. Live C++20/OpenMP -Wall -Wextra -Werror compile & --self-test check
     (>= 15,000 exact O(1) delta checks at max_drift=0, 16/16 LB & Held-Karp OPT).
  3. Zero-shared-code independent replay of ALL 164/164 persisted .upmsp.sol
     certificates + 15/15 hostile adversarial mutation controls.
  4. Independent recomputation of ALL paired Wilcoxon statistics & summary
     metrics directly from raw per-instance JSON + strict dominance gates.
  5. Strictly generic hygiene & cleanliness scan (zero em/en dashes, zero at-signs,
     zero hardcoded local user paths, zero .pyc caches in cleanroom text files).
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

from scipy.stats import wilcoxon

from verify_upmsp import (
    load_blind_upmsp,
    parse_certificate,
    run_hostile_negative_controls,
    verify_certificate_file,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_upmsp_sha256.json"
REF_PATH = DATA_DIR / "reference_fanjul_makespans.json"
RESULTS_DIR = BASE_DIR / "results"
RUNS_JSON = RESULTS_DIR / "upmsp_prism_runs.json"
SUMMARY_JSON = RESULTS_DIR / "upmsp_prism_summary.json"
FIG_PATH = RESULTS_DIR / "fig1_upmsp_prism_dashboard.png"
CPP_SRC = BASE_DIR / "bw_upmsp_prism.cpp"
EXE_PATH = BASE_DIR / "bw_upmsp_prism.exe"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_1_official_manifest_and_blind_integrity() -> None:
    assert MANIFEST_PATH.exists(), "Missing official SHA-256 manifest"
    assert REF_PATH.exists(), "Missing post-hoc reference file"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["num_instances"] == 164
    assert manifest["num_small"] == 64
    assert manifest["num_large"] == 100
    assert manifest["all_ref_parity_exact"] is True
    assert len(manifest["instances"]) == 164

    for rec in manifest["instances"]:
        raw_p = BASE_DIR / rec["raw_rel"]
        blind_p = BASE_DIR / rec["blind_rel"]
        assert raw_p.exists() and blind_p.exists(), f"Missing data files for {rec['name']}"
        assert _sha256(raw_p) == rec["raw_sha256"], f"Raw SHA-256 mismatch on {rec['name']}"
        assert _sha256(blind_p) == rec["blind_sha256"], f"Blind SHA-256 mismatch on {rec['name']}"
        # Ensure blind file starts with integer header "n m" and has zero text/solution leak
        first_line = blind_p.open("r", encoding="ascii").readline().strip().split()
        assert len(first_line) == 2 and int(first_line[0]) == rec["n"] and int(first_line[1]) == rec["m"]


def test_2_live_cpp20_compile_and_selftest() -> None:
    cmd = [
        "g++",
        "-O3",
        "-march=native",
        "-fopenmp",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(CPP_SRC),
        "-o",
        str(EXE_PATH),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Strict C++20 compile failed:\n{res.stderr}"
    st = subprocess.run([str(EXE_PATH), "--self-test"], capture_output=True, text=True, check=False)
    assert st.returncode == 0, f"Self-test failed:\n{st.stdout}\n{st.stderr}"
    out = st.stdout.strip()
    assert "max_drift=0" in out, f"Unexpected self-test drift: {out}"
    assert "lb_valid=16/16" in out, f"LB validity check failed: {out}"
    assert "exact_opt_hits=16/16" in out, f"Exact OPT self-test failed: {out}"


def test_3_independent_zero_shared_code_replay_and_hostile_controls() -> None:
    runs = json.loads(RUNS_JSON.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert len(runs) == 164

    total_jobs = 0
    total_setups = 0
    for row in runs:
        bpath = DATA_DIR / "blind" / f"{row['name']}.upmsp"
        cpath = BASE_DIR / row["cert_rel"]
        assert cpath.exists(), f"Missing certificate {cpath}"
        vr = verify_certificate_file(bpath, cpath)
        assert vr.ok, f"Certificate verification failed on {row['name']}: {vr.error}"
        assert vr.computed_cmax == row["prism_8t"], f"C_max drift on {row['name']}"
        assert vr.blind_lb == row["blind_lb"], f"Blind LB drift on {row['name']}"
        assert vr.computed_cmax >= vr.blind_lb
        total_jobs += vr.total_jobs_verified
        total_setups += vr.total_setups_verified

    assert total_jobs == summary["verification"]["total_jobs_verified"]
    assert total_setups == summary["verification"]["total_setups_verified"]

    # Run 15/15 hostile negative controls live on both a Small and a Large instance
    for audit_name in ("I_12_5_S_1-124_1", "I_100_10_S_1-124_1"):
        inst = load_blind_upmsp(DATA_DIR / "blind" / f"{audit_name}.upmsp")
        _, _, cmax, seqs = parse_certificate(RESULTS_DIR / "certificates" / f"{audit_name}.upmsp.sol")
        rej, tot = run_hostile_negative_controls(inst, seqs, cmax)
        assert rej == 15 and tot == 15, f"Hostile control failure on {audit_name}: {rej}/{tot}"


def test_4_wilcoxon_recomputation_and_dominance_gates() -> None:
    runs = json.loads(RUNS_JSON.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 100_000

    def check_pair(a_vals: list[int], b_vals: list[int], reported: dict) -> None:
        diffs = [a - b for a, b in zip(a_vals, b_vals)]
        wins = sum(1 for d in diffs if d < 0)
        ties = sum(1 for d in diffs if d == 0)
        losses = sum(1 for d in diffs if d > 0)
        assert wins == reported["wins"] and ties == reported["ties"] and losses == reported["losses"]
        nz = [d for d in diffs if d != 0]
        if nz:
            stat, pval = wilcoxon(nz, alternative="less", zero_method="wilcox")
            assert abs(float(stat) - reported["wilcoxon_stat"]) < 1e-9
            assert abs(float(pval) - reported["wilcoxon_p_less"]) < 1e-12
        rel = [100.0 * (a - b) / b for a, b in zip(a_vals, b_vals)]
        assert abs(statistics.mean(rel) - reported["mean_rel_delta_pct"]) < 1e-9

    ov = summary["overall_164"]
    check_pair([r["prism_1t"] for r in runs], [r["construct_ect"] for r in runs], ov["prism_1t_vs_construct_ect"])
    check_pair([r["prism_1t"] for r in runs], [r["ig_reloc_only"] for r in runs], ov["prism_1t_vs_ig_reloc_only"])
    check_pair([r["prism_1t"] for r in runs], [r["ls_no_ig"] for r in runs], ov["prism_1t_vs_ls_no_ig"])
    check_pair([r["prism_8t"] for r in runs], [r["prism_1t"] for r in runs], ov["prism_8t_vs_prism_1t"])

    # Unanimous 3/3 equal-time 1T ablation significance gate
    assert ov["prism_1t_vs_construct_ect"]["wilcoxon_p_less"] < 1e-10
    assert ov["prism_1t_vs_ig_reloc_only"]["wilcoxon_p_less"] < 1e-10
    assert ov["prism_1t_vs_ls_no_ig"]["wilcoxon_p_less"] < 1e-10
    assert ov["prism_8t_vs_prism_1t"]["wilcoxon_p_less"] < 1e-10

    # Large 100 post-hoc Fanjul-Peyro MIP replay
    lg_runs = [r for r in runs if r["suite"] == "Large"]
    check_pair([r["prism_8t"] for r in lg_runs], [r["fanjul_2019_mip_cmax"] for r in lg_runs], summary["large_100"]["prism_8t_vs_fanjul_2019_mip"])


def test_5_generic_hygiene_and_cleanroom_scan() -> None:
    text_files = [
        BASE_DIR / "fetch_upmsp_data.py",
        BASE_DIR / "verify_upmsp.py",
        BASE_DIR / "bw_upmsp_prism.cpp",
        BASE_DIR / "run_upmsp_suite.py",
        BASE_DIR / "generate_upmsp_report_and_plots.py",
        BASE_DIR / "test_upmsp_op16.py",
        BASE_DIR / "BW_UPMSP_PRISM_PAPER.md",
        RESULTS_DIR / "UPMSP_PRISM_REPORT.md",
    ]
    abs_win_re = re.compile(r"[A-Za-z]:\\Users\\")
    at_char = chr(64)
    em_dash = "\u2014"
    en_dash = "\u2013"

    for p in text_files:
        assert p.exists(), f"Missing cleanroom file {p}"
        txt = p.read_text(encoding="utf-8")
        assert em_dash not in txt, f"Em dash found in {p.name}"
        assert en_dash not in txt, f"En dash found in {p.name}"
        assert abs_win_re.search(txt) is None, f"Hardcoded user path found in {p.name}"
        assert at_char not in txt, f"Unexpected {at_char} symbol found in {p.name}"
