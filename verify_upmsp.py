#!/usr/bin/env python3
"""
BW-UPMSP-PRISM Independent Zero-Shared-Code Certificate Verifier
================================================================
Independently parses a strictly blind UPMSP instance (.upmsp) and a solver
schedule certificate (.upmsp.sol), recomputing EVERY axiom of the Unrelated
Parallel Machine Scheduling Problem with Sequence-Dependent Setup Times
(R | s_{ijk} | C_{max}) from scratch:

  1. Exact machine count (m machines, 0..m-1).
  2. Complete, disjoint job partition (every job 0..n-1 assigned to
     exactly ONE machine, ZERO duplicates, ZERO omissions, ZERO out-of-range).
  3. Exact per-machine completion time:
       C_k = sum_{t=0..L_k-1} p[k][seq[t]] + sum_{t=1..L_k-1} s[k][seq[t-1]][seq[t]]
     (with C_k = 0 if machine k is empty, and exact start/end timeline trace).
  4. Exact global makespan C_max = max_k C_k with ZERO drift vs reported C_max.
  5. Independent setup-aware blind lower bound LB <= C_max check.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple


class UPMSPInstance(NamedTuple):
    n: int
    m: int
    p: List[List[int]]          # p[k][j]
    s: List[List[List[int]]]    # s[k][i][j]


class VerificationResult(NamedTuple):
    ok: bool
    error: Optional[str]
    n: int
    m: int
    computed_cmax: int
    reported_cmax: int
    blind_lb: int
    machine_loads: List[int]
    total_jobs_verified: int
    total_setups_verified: int
    total_processing_sum: int
    total_setup_sum: int


def load_blind_upmsp(path: Path) -> UPMSPInstance:
    raw = path.read_text(encoding="ascii").split()
    it = iter(map(int, raw))
    n = next(it)
    m = next(it)
    if n <= 0 or m <= 0:
        raise ValueError(f"Invalid dimensions n={n}, m={m}")
    p = [[next(it) for _ in range(n)] for _ in range(m)]
    s = [[[next(it) for _ in range(n)] for _ in range(n)] for _ in range(m)]
    try:
        next(it)
        raise ValueError("Unexpected trailing tokens in blind .upmsp file")
    except StopIteration:
        pass
    return UPMSPInstance(n=n, m=m, p=p, s=s)


def compute_independent_blind_lb(inst: UPMSPInstance) -> int:
    """
    Mathematically proven valid blind lower bound:
      LB_1 = max_j min_k p[k][j]
      e_first(j)  = min_k p[k][j]
      e_follow(j) = min_k (p[k][j] + min_{i != j} s[k][i][j])
      delta(j)    = e_follow(j) - e_first(j) >= 0
      At most m jobs can be first on their machine, so at least max(0, n-m)
      jobs must pay incoming setup delta(j).
      W_min = sum_j e_first(j) + sum of smallest max(0, n-m) values of delta(j)
      LB_2 = ceil(W_min / m)
      LB = max(LB_1, LB_2).
    """
    n, m, p, s = inst.n, inst.m, inst.p, inst.s
    e_first: List[int] = []
    deltas: List[int] = []
    lb1 = 0
    for j in range(n):
        best_p = min(p[k][j] for k in range(m))
        if best_p > lb1:
            lb1 = best_p
        e_first.append(best_p)
        if n > 1:
            best_f = min(
                p[k][j] + min(s[k][i][j] for i in range(n) if i != j)
                for k in range(m)
            )
        else:
            best_f = best_p
        deltas.append(best_f - best_p)

    deltas.sort()
    followers = max(0, n - m)
    w_min = sum(e_first) + sum(deltas[:followers])
    lb2 = (w_min + m - 1) // m
    return max(lb1, lb2)


def parse_certificate(cert_path: Path) -> Tuple[int, int, int, List[List[int]]]:
    """
    Certificate format (.upmsp.sol):
      Line 1: n m reported_cmax
      Next m lines: machine_id count job_0 job_1 ... job_{count-1}
    """
    lines = [ln.strip() for ln in cert_path.read_text(encoding="ascii").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty certificate file")
    hdr = list(map(int, lines[0].split()))
    if len(hdr) != 3:
        raise ValueError(f"Expected 3 header ints (n m cmax), got {len(hdr)}")
    n, m, reported_cmax = hdr
    if len(lines) != 1 + m:
        raise ValueError(f"Expected {1 + m} lines in certificate, got {len(lines)}")
    seqs: List[List[int]] = []
    for k in range(m):
        toks = list(map(int, lines[1 + k].split()))
        if len(toks) < 2:
            raise ValueError(f"Machine line {k} too short")
        mid, cnt = toks[0], toks[1]
        if mid != k:
            raise ValueError(f"Machine id mismatch: expected {k}, got {mid}")
        seq = toks[2:]
        if len(seq) != cnt:
            raise ValueError(f"Machine {k} count mismatch: declared {cnt}, got {len(seq)}")
        seqs.append(seq)
    return n, m, reported_cmax, seqs


def verify_schedule_arrays(
    inst: UPMSPInstance,
    seqs: List[List[int]],
    reported_cmax: int,
    blind_lb: Optional[int] = None,
) -> VerificationResult:
    n, m, p, s = inst.n, inst.m, inst.p, inst.s
    lb = compute_independent_blind_lb(inst) if blind_lb is None else blind_lb

    if len(seqs) != m:
        return VerificationResult(False, f"Machine count mismatch: {len(seqs)} != {m}", n, m, -1, reported_cmax, lb, [], 0, 0, 0, 0)

    seen = [False] * n
    loads: List[int] = []
    total_jobs = 0
    total_setups = 0
    total_proc = 0
    total_setup_t = 0

    for k, seq in enumerate(seqs):
        cur_time = 0
        prev_job = -1
        for pos, job in enumerate(seq):
            if not isinstance(job, int) or job < 0 or job >= n:
                return VerificationResult(False, f"Out-of-range job {job} on machine {k} pos {pos}", n, m, -1, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)
            if seen[job]:
                return VerificationResult(False, f"Duplicate job {job} on machine {k} pos {pos}", n, m, -1, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)
            seen[job] = True
            if prev_job >= 0:
                st = s[k][prev_job][job]
                if st < 0:
                    return VerificationResult(False, f"Negative setup s[{k}][{prev_job}][{job}]={st}", n, m, -1, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)
                cur_time += st
                total_setups += 1
                total_setup_t += st
            pt = p[k][job]
            if pt <= 0:
                return VerificationResult(False, f"Non-positive proc time p[{k}][{job}]={pt}", n, m, -1, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)
            cur_time += pt
            total_proc += pt
            total_jobs += 1
            prev_job = job
        loads.append(cur_time)

    missing = [j for j in range(n) if not seen[j]]
    if missing:
        return VerificationResult(False, f"Missing {len(missing)} jobs (first={missing[0]})", n, m, -1, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)

    cmax = max(loads) if loads else 0
    if cmax != reported_cmax:
        return VerificationResult(False, f"Makespan drift: computed={cmax} vs reported={reported_cmax}", n, m, cmax, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)

    if cmax < lb:
        return VerificationResult(False, f"Impossible makespan below proven blind LB: {cmax} < {lb}", n, m, cmax, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)

    return VerificationResult(True, None, n, m, cmax, reported_cmax, lb, loads, total_jobs, total_setups, total_proc, total_setup_t)


def verify_certificate_file(blind_path: Path, cert_path: Path) -> VerificationResult:
    inst = load_blind_upmsp(blind_path)
    lb = compute_independent_blind_lb(inst)
    try:
        cn, cm, reported_cmax, seqs = parse_certificate(cert_path)
    except Exception as exc:
        return VerificationResult(False, f"Certificate parse error: {exc}", inst.n, inst.m, -1, -1, lb, [], 0, 0, 0, 0)
    if cn != inst.n or cm != inst.m:
        return VerificationResult(False, f"Dimension mismatch: cert ({cn},{cm}) vs inst ({inst.n},{inst.m})", inst.n, inst.m, -1, reported_cmax, lb, [], 0, 0, 0, 0)
    return verify_schedule_arrays(inst, seqs, reported_cmax, blind_lb=lb)


def run_hostile_negative_controls(inst: UPMSPInstance, valid_seqs: List[List[int]], valid_cmax: int) -> Tuple[int, int]:
    """
    15 hostile adversarial mutations that a sound verifier MUST reject (15/15).
    Returns (rejected_count, total_controls).
    """
    n, m = inst.n, inst.m
    lb = compute_independent_blind_lb(inst)
    controls: List[Tuple[str, List[List[int]], int]] = []

    def clone() -> List[List[int]]:
        return [list(seq) for seq in valid_seqs]

    non_empty = [k for k in range(m) if len(valid_seqs[k]) >= 1]
    k0 = non_empty[0]
    k1 = non_empty[1] if len(non_empty) > 1 else (0 if k0 != 0 else 1)

    # 1. Under-reported makespan (-1)
    controls.append(("under_reported_cmax_minus_1", clone(), valid_cmax - 1))
    # 2. Over-reported makespan (+1)
    controls.append(("over_reported_cmax_plus_1", clone(), valid_cmax + 1))
    # 3. Zero reported makespan
    controls.append(("zero_reported_cmax", clone(), 0))
    # 4. Negative reported makespan
    controls.append(("negative_reported_cmax", clone(), -5))
    # 5. Dropped job from machine k0
    s5 = clone()
    dropped = s5[k0].pop()
    controls.append(("dropped_job", s5, valid_cmax))
    # 6. Duplicate job on same machine
    s6 = clone()
    s6[k0].append(s6[k0][0])
    controls.append(("duplicate_same_machine", s6, valid_cmax))
    # 7. Duplicate job across two machines (replacing another job)
    s7 = clone()
    if s7[k1]:
        s7[k1][0] = s7[k0][0]
    else:
        s7[k1].append(s7[k0][0])
    controls.append(("duplicate_cross_machine", s7, valid_cmax))
    # 8. Out-of-range job id = n
    s8 = clone()
    s8[k0][0] = n
    controls.append(("oob_job_n", s8, valid_cmax))
    # 9. Negative job id = -1
    s9 = clone()
    s9[k0][0] = -1
    controls.append(("negative_job_id", s9, valid_cmax))
    # 10. Extra machine appended
    s10 = clone()
    s10.append([])
    controls.append(("extra_machine", s10, valid_cmax))
    # 11. Missing machine truncated
    s11 = clone()[:-1]
    controls.append(("missing_machine", s11, valid_cmax))
    # 12. All machines empty
    controls.append(("all_empty_machines", [[] for _ in range(m)], valid_cmax))
    # 13. All jobs piled onto machine 0 with stale makespan
    s13 = [[j for j in range(n)]] + [[] for _ in range(m - 1)]
    controls.append(("piled_machine0_stale_cmax", s13, valid_cmax))
    # 14. Swap two jobs across machines with stale/wrong makespan (-1)
    s14 = clone()
    if s14[k1]:
        s14[k0][0], s14[k1][0] = s14[k1][0], s14[k0][0]
    else:
        s14[k1].append(s14[k0].pop(0))
    # Force wrong reported cmax regardless of actual change
    actual14 = verify_schedule_arrays(inst, s14, -999, blind_lb=lb).computed_cmax
    controls.append(("cross_swap_stale_cmax", s14, actual14 - 1))
    # 15. Reversed sequence on longest machine with corrupted makespan
    s15 = clone()
    k_long = max(range(m), key=lambda k: len(s15[k]))
    s15[k_long].reverse()
    actual15 = verify_schedule_arrays(inst, s15, -999, blind_lb=lb).computed_cmax
    controls.append(("reversed_seq_corrupted_cmax", s15, actual15 + 3))

    rejected = 0
    for name, seqs_mut, cmax_mut in controls:
        res = verify_schedule_arrays(inst, seqs_mut, cmax_mut, blind_lb=lb)
        if not res.ok:
            rejected += 1
        else:
            raise AssertionError(f"Hostile control {name} was unexpectedly accepted!")
    return rejected, len(controls)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python verify_upmsp.py <blind.upmsp> <cert.upmsp.sol>")
        sys.exit(2)
    res = verify_certificate_file(Path(sys.argv[1]), Path(sys.argv[2]))
    print(res)
    sys.exit(0 if res.ok else 1)
