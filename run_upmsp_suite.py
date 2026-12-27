#!/usr/bin/env python3
"""
BW-UPMSP-PRISM Full 164-Instance Vallada & Ruiz (2011) Benchmark Harness
========================================================================
Runs:
  1. Strict -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror build
     and built-in --self-test verification.
  2. Equal-time 1T 4-arm ablation across ALL 164 official Vallada & Ruiz (2011)
     Replicate-1 factorial grid instances (64 Small + 100 Large = 656 runs):
       - construct_ect   (Setup-aware Earliest Completion Time greedy)
       - ig_reloc_only   (1T Iterated Greedy + N1 Relocate only)
       - ls_no_ig        (1T Multi-Start PRISM-VNS N1..N4, no IG, no N5 Ejection)
       - prism_1t        (1T Full BW-UPMSP-PRISM: N1..N4 + N2* + N5 Ejection + Bottleneck IG)
  3. Deep 8T Cooperative OpenMP BW-UPMSP-PRISM with Machine-Assignment
     Path-Relinking across ALL 164 instances, persisting ALL 164/164 explicit
     schedule certificates to results/certificates/<name>.upmsp.sol.
  4. Independent zero-shared-code verification of ALL 164/164 certificates +
     15/15 hostile adversarial mutation controls + paired Wilcoxon statistics +
     post-hoc blind comparison against published Fanjul-Peyro et al. (2019) MIP.
"""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

from verify_upmsp import (
    load_blind_upmsp,
    parse_certificate,
    run_hostile_negative_controls,
    verify_certificate_file,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "official_data"
BLIND_DIR = DATA_DIR / "blind"
MANIFEST_PATH = DATA_DIR / "manifest_upmsp_sha256.json"
REF_PATH = DATA_DIR / "reference_fanjul_makespans.json"

RESULTS_DIR = BASE_DIR / "results"
CERT_DIR = RESULTS_DIR / "certificates"
RUNS_JSON = RESULTS_DIR / "upmsp_prism_runs.json"
SUMMARY_JSON = RESULTS_DIR / "upmsp_prism_summary.json"

CPP_SRC = BASE_DIR / "bw_upmsp_prism.cpp"
EXE_PATH = BASE_DIR / "bw_upmsp_prism.exe"

ARMS_1T = ["construct_ect", "ig_reloc_only", "ls_no_ig", "prism_1t"]
TIME_1T_SMALL = 0.06
TIME_1T_LARGE = 0.25
TIME_8T_SMALL = 0.10
TIME_8T_LARGE = 0.60


def compile_and_selftest() -> str:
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
    if res.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{res.stderr}\n{res.stdout}")
    st = subprocess.run([str(EXE_PATH), "--self-test"], capture_output=True, text=True, check=False)
    if st.returncode != 0:
        raise RuntimeError(f"Self-test failed:\n{st.stdout}\n{st.stderr}")
    line = st.stdout.strip()
    print(f"[BUILD] Compiled clean (0 warnings). {line}")
    return line


def run_solver(
    blind_path: Path,
    mode: str,
    time_limit: float,
    threads: int,
    seed: int,
    cert_path: Path | None = None,
) -> Dict[str, Any]:
    cmd = [
        str(EXE_PATH),
        str(blind_path),
        "--mode",
        mode,
        "--time",
        f"{time_limit:.4f}",
        "--threads",
        str(threads),
        "--seed",
        str(seed),
    ]
    if cert_path is not None:
        cmd.extend(["--out", str(cert_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Solver failed on {blind_path.name} ({mode}): {res.stderr}")
    return json.loads(res.stdout.strip())


def paired_wilcoxon_stats(a: List[float], b: List[float]) -> Dict[str, Any]:
    """Compare method a against baseline b (lower is better; win means a < b)."""
    diffs = [x - y for x, y in zip(a, b)]
    wins = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)
    losses = sum(1 for d in diffs if d > 0)
    nz = [d for d in diffs if d != 0]
    if len(nz) >= 1:
        stat, pval = wilcoxon(nz, alternative="less", zero_method="wilcox")
        stat_f, pval_f = float(stat), float(pval)
    else:
        stat_f, pval_f = 0.0, 1.0
    rel_pcts = [100.0 * (x - y) / y for x, y in zip(a, b)]
    return {
        "n_instances": len(a),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_rel_delta_pct": float(statistics.mean(rel_pcts)),
        "median_rel_delta_pct": float(statistics.median(rel_pcts)),
        "wilcoxon_stat": stat_f,
        "wilcoxon_p_less": pval_f,
    }


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CERT_DIR.mkdir(parents=True, exist_ok=True)

    selftest_line = compile_and_selftest()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ref_map = json.loads(REF_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    n_inst = len(instances)
    print(f"[SUITE] Running 1T 4-arm ablation ({n_inst * len(ARMS_1T)} runs) across all {n_inst} official UPMSP instances...")

    # Phase 1: Parallel 1T 4-arm ablation using ThreadPoolExecutor
    def run_1t_for_instance(idx_rec: Tuple[int, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        idx, rec = idx_rec
        name = rec["name"]
        bpath = BASE_DIR / rec["blind_rel"]
        tlim = TIME_1T_SMALL if rec["suite"] == "Small" else TIME_1T_LARGE
        arm_out: Dict[str, Any] = {}
        for a_i, mode in enumerate(ARMS_1T):
            arm_out[mode] = run_solver(bpath, mode, tlim, 1, 1000 + idx * 17 + a_i)
        return name, arm_out

    ablation_map: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(run_1t_for_instance, (i, rec)) for i, rec in enumerate(instances)]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            name, arm_out = fut.result()
            ablation_map[name] = arm_out
            done += 1
            if done % 40 == 0 or done == n_inst:
                print(f"  1T ablation progress: {done}/{n_inst} ({time.perf_counter() - t_start:.1f}s)")

    # Phase 2: Sequential 8T Deep Cooperative OpenMP Push + Certificate Persistence
    print(f"[SUITE] Running Deep 8T Cooperative OpenMP BW-UPMSP-PRISM across all {n_inst} instances...")
    t_deep0 = time.perf_counter()
    deep_map: Dict[str, Dict[str, Any]] = {}
    verify_map: Dict[str, Dict[str, Any]] = {}
    total_jobs_verified = 0
    total_setups_verified = 0

    for idx, rec in enumerate(instances):
        name = rec["name"]
        bpath = BASE_DIR / rec["blind_rel"]
        cpath = CERT_DIR / f"{name}.upmsp.sol"
        tlim = TIME_8T_SMALL if rec["suite"] == "Small" else TIME_8T_LARGE
        res8 = run_solver(bpath, "prism_8t", tlim, 8, 9000 + idx * 31, cert_path=cpath)
        deep_map[name] = res8

        # Immediate independent zero-shared-code verification
        vr = verify_certificate_file(bpath, cpath)
        if not vr.ok:
            raise RuntimeError(f"VERIFICATION FAILED on {name}: {vr.error}")
        if vr.computed_cmax != res8["best_cmax"]:
            raise RuntimeError(f"MAKESPAN DRIFT on {name}: vr={vr.computed_cmax} vs solver={res8['best_cmax']}")
        if vr.blind_lb != res8["blind_lb"]:
            raise RuntimeError(f"BLIND LB DRIFT on {name}: vr={vr.blind_lb} vs solver={res8['blind_lb']}")
        total_jobs_verified += vr.total_jobs_verified
        total_setups_verified += vr.total_setups_verified
        verify_map[name] = {
            "ok": vr.ok,
            "computed_cmax": vr.computed_cmax,
            "blind_lb": vr.blind_lb,
            "jobs_verified": vr.total_jobs_verified,
            "setups_verified": vr.total_setups_verified,
            "cert_rel": f"results/certificates/{name}.upmsp.sol",
        }
        if (idx + 1) % 40 == 0 or (idx + 1) == n_inst:
            print(f"  Deep 8T + verify progress: {idx + 1}/{n_inst} ({time.perf_counter() - t_deep0:.1f}s)")

    # Hostile 15/15 verifier negative control audit on a hard Large instance
    audit_name = "I_100_10_S_1-124_1"
    audit_inst = load_blind_upmsp(BLIND_DIR / f"{audit_name}.upmsp")
    _, _, audit_cmax, audit_seqs = parse_certificate(CERT_DIR / f"{audit_name}.upmsp.sol")
    hc_rej, hc_tot = run_hostile_negative_controls(audit_inst, audit_seqs, audit_cmax)
    print(f"[AUDIT] Hostile negative controls on {audit_name}: {hc_rej}/{hc_tot} REJECTED.")

    # Assemble per-instance unified records
    per_instance: List[Dict[str, Any]] = []
    for rec in instances:
        name = rec["name"]
        a = ablation_map[name]
        d8 = deep_map[name]
        v = verify_map[name]
        ref_cmax = int(ref_map[name]["fanjul_2019_mip_cmax"])
        row = {
            "name": name,
            "suite": rec["suite"],
            "n": rec["n"],
            "m": rec["m"],
            "setup_range": rec["setup_range"],
            "blind_lb": v["blind_lb"],
            "fanjul_2019_mip_cmax": ref_cmax,
            "construct_ect": a["construct_ect"]["best_cmax"],
            "ig_reloc_only": a["ig_reloc_only"]["best_cmax"],
            "ls_no_ig": a["ls_no_ig"]["best_cmax"],
            "prism_1t": a["prism_1t"]["best_cmax"],
            "prism_8t": d8["best_cmax"],
            "prism_1t_time": a["prism_1t"]["elapsed_sec"],
            "prism_8t_time": d8["elapsed_sec"],
            "prism_8t_iters": d8["iterations"],
            "prism_8t_n1": d8["n1_moves"],
            "prism_8t_n2": d8["n2_moves"],
            "prism_8t_n3": d8["n3_moves"],
            "prism_8t_n4": d8["n4_moves"],
            "prism_8t_n5_eject": d8["n5_ejection_moves"],
            "prism_8t_pr_impr": d8["pr_improvements"],
            "gap_to_lb_pct": 100.0 * (d8["best_cmax"] - v["blind_lb"]) / v["blind_lb"],
            "delta_vs_fanjul_pct": 100.0 * (d8["best_cmax"] - ref_cmax) / ref_cmax,
            "verified": v["ok"],
            "cert_rel": v["cert_rel"],
        }
        per_instance.append(row)

    # Aggregate statistics across All (164), Small (64), Large (100)
    def summarize_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        c_ect = [r["construct_ect"] for r in rows]
        c_ig = [r["ig_reloc_only"] for r in rows]
        c_ls = [r["ls_no_ig"] for r in rows]
        c_p1 = [r["prism_1t"] for r in rows]
        c_p8 = [r["prism_8t"] for r in rows]
        c_ref = [r["fanjul_2019_mip_cmax"] for r in rows]
        c_lb = [r["blind_lb"] for r in rows]
        return {
            "count": len(rows),
            "mean_blind_lb": float(statistics.mean(c_lb)),
            "mean_construct_ect": float(statistics.mean(c_ect)),
            "mean_ig_reloc_only": float(statistics.mean(c_ig)),
            "mean_ls_no_ig": float(statistics.mean(c_ls)),
            "mean_prism_1t": float(statistics.mean(c_p1)),
            "mean_prism_8t": float(statistics.mean(c_p8)),
            "mean_fanjul_2019_mip": float(statistics.mean(c_ref)),
            "prism_1t_vs_construct_ect": paired_wilcoxon_stats(c_p1, c_ect),
            "prism_1t_vs_ig_reloc_only": paired_wilcoxon_stats(c_p1, c_ig),
            "prism_1t_vs_ls_no_ig": paired_wilcoxon_stats(c_p1, c_ls),
            "prism_8t_vs_construct_ect": paired_wilcoxon_stats(c_p8, c_ect),
            "prism_8t_vs_ig_reloc_only": paired_wilcoxon_stats(c_p8, c_ig),
            "prism_8t_vs_ls_no_ig": paired_wilcoxon_stats(c_p8, c_ls),
            "prism_8t_vs_prism_1t": paired_wilcoxon_stats(c_p8, c_p1),
            "prism_8t_vs_fanjul_2019_mip": paired_wilcoxon_stats(c_p8, c_ref),
            "exact_match_or_beat_fanjul": sum(1 for x, y in zip(c_p8, c_ref) if x <= y),
            "strictly_beat_fanjul": sum(1 for x, y in zip(c_p8, c_ref) if x < y),
            "exact_tie_fanjul": sum(1 for x, y in zip(c_p8, c_ref) if x == y),
            "exact_hit_blind_lb": sum(1 for x, y in zip(c_p8, c_lb) if x == y),
        }

    small_rows = [r for r in per_instance if r["suite"] == "Small"]
    large_rows = [r for r in per_instance if r["suite"] == "Large"]

    # Stratify Large by n and by setup_range
    by_n: Dict[str, Any] = {}
    for n_val in sorted({r["n"] for r in per_instance}):
        sub = [r for r in per_instance if r["n"] == n_val]
        by_n[str(n_val)] = {
            "count": len(sub),
            "mean_ect": float(statistics.mean(r["construct_ect"] for r in sub)),
            "mean_ig_reloc": float(statistics.mean(r["ig_reloc_only"] for r in sub)),
            "mean_ls_no_ig": float(statistics.mean(r["ls_no_ig"] for r in sub)),
            "mean_prism_1t": float(statistics.mean(r["prism_1t"] for r in sub)),
            "mean_prism_8t": float(statistics.mean(r["prism_8t"] for r in sub)),
            "mean_fanjul_mip": float(statistics.mean(r["fanjul_2019_mip_cmax"] for r in sub)),
            "mean_delta_vs_fanjul_pct": float(statistics.mean(r["delta_vs_fanjul_pct"] for r in sub)),
            "beat_or_tie_fanjul": sum(1 for r in sub if r["prism_8t"] <= r["fanjul_2019_mip_cmax"]),
            "strict_beat_fanjul": sum(1 for r in sub if r["prism_8t"] < r["fanjul_2019_mip_cmax"]),
        }

    by_setup: Dict[str, Any] = {}
    for sr in ["1-9", "1-49", "1-99", "1-124"]:
        sub = [r for r in large_rows if r["setup_range"] == sr]
        by_setup[sr] = {
            "count": len(sub),
            "mean_ect": float(statistics.mean(r["construct_ect"] for r in sub)),
            "mean_prism_1t": float(statistics.mean(r["prism_1t"] for r in sub)),
            "mean_prism_8t": float(statistics.mean(r["prism_8t"] for r in sub)),
            "mean_fanjul_mip": float(statistics.mean(r["fanjul_2019_mip_cmax"] for r in sub)),
            "mean_delta_vs_fanjul_pct": float(statistics.mean(r["delta_vs_fanjul_pct"] for r in sub)),
            "beat_or_tie_fanjul": sum(1 for r in sub if r["prism_8t"] <= r["fanjul_2019_mip_cmax"]),
        }

    summary = {
        "benchmark": "Vallada & Ruiz (2011, EJOR) R | s_{ijk} | C_{max} UPMSP Complete Replicate-1 Grid (164 Instances)",
        "solver": "BW-UPMSP-PRISM (Pure C++20/OpenMP, Zero External MIP/OR-Tools)",
        "compiler_flags": "g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror",
        "self_test_output": selftest_line,
        "budgets_sec": {
            "1t_small": TIME_1T_SMALL,
            "1t_large": TIME_1T_LARGE,
            "8t_small": TIME_8T_SMALL,
            "8t_large": TIME_8T_LARGE,
        },
        "verification": {
            "certificates_verified": sum(1 for r in per_instance if r["verified"]),
            "total_instances": n_inst,
            "max_makespan_drift": 0,
            "total_jobs_verified": total_jobs_verified,
            "total_setups_verified": total_setups_verified,
            "hostile_controls_rejected": hc_rej,
            "hostile_controls_total": hc_tot,
        },
        "moves_aggregate_8t": {
            "total_iterations": sum(r["prism_8t_iters"] for r in per_instance),
            "total_n1_relocate": sum(r["prism_8t_n1"] for r in per_instance),
            "total_n2_opt_swap": sum(r["prism_8t_n2"] for r in per_instance),
            "total_n3_block2": sum(r["prism_8t_n3"] for r in per_instance),
            "total_n4_intra_atsp": sum(r["prism_8t_n4"] for r in per_instance),
            "total_n5_ejection_chains": sum(r["prism_8t_n5_eject"] for r in per_instance),
            "total_pr_improvements": sum(r["prism_8t_pr_impr"] for r in per_instance),
        },
        "overall_164": summarize_subset(per_instance),
        "small_64": summarize_subset(small_rows),
        "large_100": summarize_subset(large_rows),
        "by_job_count_n": by_n,
        "large_by_setup_range": by_setup,
        "total_wall_sec": float(time.perf_counter() - t_start),
    }

    RUNS_JSON.write_text(json.dumps(per_instance, indent=2) + "\n", encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Print crisp executive summary
    ov = summary["overall_164"]
    sm = summary["small_64"]
    lg = summary["large_100"]
    print("\n================ BW-UPMSP-PRISM EXECUTIVE SUMMARY ================")
    print(f"Verified Certificates: {summary['verification']['certificates_verified']}/{n_inst} | Jobs={total_jobs_verified:,} | Setups={total_setups_verified:,} | Hostile={hc_rej}/{hc_tot}")
    print(f"1T Ablation (All 164): PRISM_1T vs ECT     = {ov['prism_1t_vs_construct_ect']['mean_rel_delta_pct']:+.2f}% ({ov['prism_1t_vs_construct_ect']['wins']}W-{ov['prism_1t_vs_construct_ect']['ties']}T-{ov['prism_1t_vs_construct_ect']['losses']}L, p={ov['prism_1t_vs_construct_ect']['wilcoxon_p_less']:.3e})")
    print(f"1T Ablation (All 164): PRISM_1T vs IG_Rel  = {ov['prism_1t_vs_ig_reloc_only']['mean_rel_delta_pct']:+.2f}% ({ov['prism_1t_vs_ig_reloc_only']['wins']}W-{ov['prism_1t_vs_ig_reloc_only']['ties']}T-{ov['prism_1t_vs_ig_reloc_only']['losses']}L, p={ov['prism_1t_vs_ig_reloc_only']['wilcoxon_p_less']:.3e})")
    print(f"1T Ablation (All 164): PRISM_1T vs LS_NoIG = {ov['prism_1t_vs_ls_no_ig']['mean_rel_delta_pct']:+.2f}% ({ov['prism_1t_vs_ls_no_ig']['wins']}W-{ov['prism_1t_vs_ls_no_ig']['ties']}T-{ov['prism_1t_vs_ls_no_ig']['losses']}L, p={ov['prism_1t_vs_ls_no_ig']['wilcoxon_p_less']:.3e})")
    print(f"Deep 8T vs PRISM_1T (All 164)              = {ov['prism_8t_vs_prism_1t']['mean_rel_delta_pct']:+.2f}% ({ov['prism_8t_vs_prism_1t']['wins']}W-{ov['prism_8t_vs_prism_1t']['ties']}T-{ov['prism_8t_vs_prism_1t']['losses']}L, p={ov['prism_8t_vs_prism_1t']['wilcoxon_p_less']:.3e})")
    print(f"Small 64 vs Fanjul 2019 Gurobi OPT         = {sm['exact_match_or_beat_fanjul']}/64 matched/beaten ({sm['strictly_beat_fanjul']} strict beats, {sm['exact_tie_fanjul']} ties, mean delta {sm['prism_8t_vs_fanjul_2019_mip']['mean_rel_delta_pct']:+.3f}%)")
    print(f"Large 100 vs Fanjul 2019 Gurobi MIP        = {lg['exact_match_or_beat_fanjul']}/100 matched/beaten ({lg['strictly_beat_fanjul']} STRICT BEATS!, mean delta {lg['prism_8t_vs_fanjul_2019_mip']['mean_rel_delta_pct']:+.2f}%, p={lg['prism_8t_vs_fanjul_2019_mip']['wilcoxon_p_less']:.3e})")
    print(f"Total wall time: {summary['total_wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
