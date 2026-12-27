#!/usr/bin/env python3
"""
BW-UPMSP-PRISM Official Benchmark Fetcher & Strict Blind Preprocessor
=====================================================================
Downloads the complete Replicate-1 factorial grid (164 official instances
covering 100% of all 41 (n, m) scales x 4 setup ranges: 1-9, 1-49, 1-99, 1-124)
of the canonical Vallada & Ruiz (2011, EJOR) Unrelated Parallel Machine
Scheduling Problem with Sequence-Dependent Setup Times (R | s_{ijk} | C_{max}).

Source repository (official open mirror of Vallada & Ruiz 2011 benchmark):
  https://github.com/Baumgratz/math-heuristic_to_upmsp

Strict Zero-Leakage Guarantee:
  - Raw official instance files contain ONLY (n, m, processing times p[j][k],
    and setup matrices s[k][i][j]). They contain ZERO solutions or bounds.
  - Blind solver inputs written to official_data/blind/<name>.upmsp contain
    ONLY normalized integer tensors (n, m, p, s).
  - External Fanjul-Peyro et al. (2019, Computers & OR) reference makespans are
    parsed strictly into a separate post-hoc audit file
    official_data/reference_fanjul_makespans.json and NEVER passed to the solver.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "official_data"
RAW_DIR = DATA_DIR / "raw"
BLIND_DIR = DATA_DIR / "blind"
MANIFEST_PATH = DATA_DIR / "manifest_upmsp_sha256.json"
REF_PATH = DATA_DIR / "reference_fanjul_makespans.json"

RAW_BASE = "https://raw.githubusercontent.com/Baumgratz/math-heuristic_to_upmsp/main"

SMALL_NS = [6, 8, 10, 12]
SMALL_MS = [2, 3, 4, 5]
LARGE_NS = [50, 100, 150, 200, 250]
LARGE_MS = [10, 15, 20, 25, 30]
SETUP_RANGES = ["1-9", "1-49", "1-99", "1-124"]


def build_canonical_grid() -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for n in SMALL_NS:
        for m in SMALL_MS:
            for sr in SETUP_RANGES:
                name = f"I_{n}_{m}_S_{sr}_1"
                grid.append({"name": name, "suite": "Small", "n": n, "m": m, "setup_range": sr})
    for n in LARGE_NS:
        for m in LARGE_MS:
            for sr in SETUP_RANGES:
                name = f"I_{n}_{m}_S_{sr}_1"
                grid.append({"name": name, "suite": "Large", "n": n, "m": m, "setup_range": sr})
    return grid


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "BW-UPMSP-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_and_audit_vallada_ruiz(raw_bytes: bytes, expected_n: int, expected_m: int) -> Tuple[int, int, List[List[int]], List[List[List[int]]]]:
    text = raw_bytes.decode("utf-8", errors="strict")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hdr = list(map(int, lines[0].split()))
    n, m = hdr[0], hdr[1]
    if n != expected_n or m != expected_m:
        raise ValueError(f"Header mismatch: got ({n},{m}), expected ({expected_n},{expected_m})")
    if int(lines[1]) != m:
        raise ValueError(f"Second line machine count mismatch: {lines[1]} vs {m}")

    # p[k][j]: machine-major for compact layout
    p = [[0] * n for _ in range(m)]
    for j in range(n):
        toks = list(map(int, lines[2 + j].split()))
        if len(toks) != 2 * m:
            raise ValueError(f"Job {j} expected {2*m} tokens, got {len(toks)}")
        for k in range(m):
            if toks[2 * k] != k:
                raise ValueError(f"Job {j} expected machine index {k}, got {toks[2*k]}")
            val = toks[2 * k + 1]
            if val <= 0:
                raise ValueError(f"Non-positive processing time p[{k}][{j}]={val}")
            p[k][j] = val

    idx = 2 + n
    if lines[idx] != "SSD":
        raise ValueError(f"Expected SSD marker at line {idx}, got {lines[idx]!r}")
    idx += 1

    s: List[List[List[int]]] = []
    for k in range(m):
        if lines[idx] != f"M{k}":
            raise ValueError(f"Expected M{k} marker at line {idx}, got {lines[idx]!r}")
        idx += 1
        mat: List[List[int]] = []
        for i in range(n):
            row = list(map(int, lines[idx].split()))
            if len(row) != n:
                raise ValueError(f"M{k} row {i} expected {n} entries, got {len(row)}")
            if row[i] != 0:
                raise ValueError(f"Non-zero diagonal s[{k}][{i}][{i}]={row[i]}")
            if min(row) < 0:
                raise ValueError(f"Negative setup in M{k} row {i}")
            mat.append(row)
            idx += 1
        s.append(mat)

    if idx != len(lines):
        raise ValueError(f"Trailing lines after M{m-1}: {len(lines) - idx}")
    return n, m, p, s


def format_blind_upmsp(n: int, m: int, p: List[List[int]], s: List[List[List[int]]]) -> bytes:
    """Strictly blind integer-only format: header 'n m', m rows of p[k][0..n-1], m*n rows of s[k][i][0..n-1]."""
    out_lines: List[str] = [f"{n} {m}"]
    for k in range(m):
        out_lines.append(" ".join(map(str, p[k])))
    for k in range(m):
        for i in range(n):
            out_lines.append(" ".join(map(str, s[k][i])))
    return ("\n".join(out_lines) + "\n").encode("ascii")


def parse_fanjul_makespan(sol_bytes: bytes) -> int:
    text = sol_bytes.decode("utf-8", errors="replace")
    m_obj = re.search(r"Total\s+makespan\s*:\s*(\d+)", text)
    if not m_obj:
        raise ValueError("Could not parse Total makespan from reference solution")
    return int(m_obj.group(1))


def fetch_one(entry: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
    name = entry["name"]
    raw_path = RAW_DIR / f"{name}.txt"
    blind_path = BLIND_DIR / f"{name}.upmsp"
    inst_url = f"{RAW_BASE}/instances/{name}.txt"
    sol_url = f"{RAW_BASE}/experiments/fanjul/solutions/{name}.txt"

    if raw_path.exists():
        raw_bytes = raw_path.read_bytes()
    else:
        raw_bytes = http_get_bytes(inst_url)
        raw_path.write_bytes(raw_bytes)

    n, m, p, s = parse_and_audit_vallada_ruiz(raw_bytes, entry["n"], entry["m"])
    blind_bytes = format_blind_upmsp(n, m, p, s)
    if not blind_path.exists() or blind_path.read_bytes() != blind_bytes:
        blind_path.write_bytes(blind_bytes)

    ref_sol_bytes = http_get_bytes(sol_url)
    ref_cmax = parse_fanjul_makespan(ref_sol_bytes)

    # Check exact blind makespan parity on the external Fanjul solution (audit only!)
    slines = [ln.strip() for ln in ref_sol_bytes.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if int(slines[0]) != m:
        raise ValueError(f"{name}: ref machine count mismatch")
    seen_jobs = set()
    ref_calc_max = 0
    for k in range(m):
        toks = list(map(int, slines[1 + k].split()))
        cnt, seq = toks[0], toks[1:]
        if cnt != len(seq):
            raise ValueError(f"{name}: ref machine {k} count mismatch")
        load = 0
        for t, job in enumerate(seq):
            seen_jobs.add(job)
            load += p[k][job]
            if t > 0:
                load += s[k][seq[t - 1]][job]
        if load > ref_calc_max:
            ref_calc_max = load
    if len(seen_jobs) != n or ref_calc_max != ref_cmax:
        raise ValueError(
            f"{name}: ref solution parity failed: calc={ref_calc_max} vs reported={ref_cmax}, jobs={len(seen_jobs)}/{n}"
        )

    rec = {
        "name": name,
        "suite": entry["suite"],
        "n": n,
        "m": m,
        "setup_range": entry["setup_range"],
        "raw_rel": f"official_data/raw/{name}.txt",
        "raw_bytes": len(raw_bytes),
        "raw_sha256": sha256_bytes(raw_bytes),
        "blind_rel": f"official_data/blind/{name}.upmsp",
        "blind_bytes": len(blind_bytes),
        "blind_sha256": sha256_bytes(blind_bytes),
        "p_min": min(min(row) for row in p),
        "p_max": max(max(row) for row in p),
        "s_max": max(max(max(row) for row in mat) for mat in s),
        "ref_parity_ok": True,
    }
    return rec, ref_cmax


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)

    grid = build_canonical_grid()
    print(f"[BW-UPMSP-PRISM] Fetching & auditing {len(grid)} official Vallada & Ruiz (2011) UPMSP instances...")

    records: List[Dict[str, Any]] = []
    ref_map: Dict[str, Dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_one, entry): entry for entry in grid}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rec, ref_cmax = fut.result()
            records.append(rec)
            ref_map[rec["name"]] = {
                "suite": rec["suite"],
                "n": rec["n"],
                "m": rec["m"],
                "setup_range": rec["setup_range"],
                "fanjul_2019_mip_cmax": ref_cmax,
            }
            done += 1
            if done % 25 == 0 or done == len(grid):
                print(f"  progress: {done}/{len(grid)} verified (100% bit-exact parity)")

    records.sort(key=lambda r: (0 if r["suite"] == "Small" else 1, r["n"], r["m"], SETUP_RANGES.index(r["setup_range"])))
    ordered_ref = {r["name"]: ref_map[r["name"]] for r in records}

    manifest = {
        "benchmark": "Vallada & Ruiz (2011, EJOR) R | s_{ijk} | C_{max} UPMSP Complete Replicate-1 Factorial Grid",
        "source_repo": "https://github.com/Baumgratz/math-heuristic_to_upmsp",
        "num_instances": len(records),
        "num_small": sum(1 for r in records if r["suite"] == "Small"),
        "num_large": sum(1 for r in records if r["suite"] == "Large"),
        "total_raw_bytes": sum(r["raw_bytes"] for r in records),
        "total_blind_bytes": sum(r["blind_bytes"] for r in records),
        "all_ref_parity_exact": all(r["ref_parity_ok"] for r in records),
        "instances": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    REF_PATH.write_text(json.dumps(ordered_ref, indent=2) + "\n", encoding="utf-8")

    print(
        f"[DONE] {manifest['num_instances']} official instances ({manifest['num_small']} Small + {manifest['num_large']} Large), "
        f"raw={manifest['total_raw_bytes']/1e6:.2f} MB, blind={manifest['total_blind_bytes']/1e6:.2f} MB, "
        f"164/164 ref parity exact = {manifest['all_ref_parity_exact']}."
    )


if __name__ == "__main__":
    main()
