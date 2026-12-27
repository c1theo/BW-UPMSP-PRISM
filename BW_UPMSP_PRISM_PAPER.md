# BW-UPMSP-PRISM: Exact O(1) Delta Variable Neighborhood Search and 3-Machine Ejection Chains for Unrelated Parallel Machine Scheduling with Sequence-Dependent Setups

**Authors:** Deen Aslam, Theo Coleman  
**Affiliation:** BespokeWorks Research  
**License:** CC-BY-4.0  

## Abstract
We present **BW-UPMSP-PRISM**, a clean-room, zero-MIP C++20/OpenMP solver for the Unrelated Parallel Machine Scheduling Problem with Sequence-Dependent Setup Times (`R | s_{ijk} | C_{max}`), evaluated across the complete Replicate-1 factorial grid of **164 official Vallada & Ruiz (2011, EJOR)** benchmarks spanning all 41 `(n, m)` scales (`n in {6..12}` Small and `n in {50..250}` Large) and all 4 setup severity regimes (`S in {1-9, 1-49, 1-99, 1-124}`). The engine combines exact `O(1)` incremental move delta calculus, lexicographic `(C_{max}, n_{crit}, sum C_k^2)` plateau breaking, setup-optimal cross-machine swaps (`N2*`), intra-machine asymmetric TSP polish (`Or-Opt(1..3)`, `Swap`, and `O(L)` prefix-sum `2-Opt`), 3-machine ejection chains (`N5`), bottleneck-biased ruin-and-recreate Iterated Greedy, and 8-island cooperative OpenMP path-relinking. In strict equal-time single-thread (`1T`) ablation (`656` runs), `PRISM_1T` unanimously sweeps all three ablated baselines across the 164 instances (`p <= 3.018e-16` paired Wilcoxon). With 8-thread cooperative scaling (`<= 0.60s` per Large instance, `$0.00` paid cloud spend), `PRISM_8T` achieves `64/64` exact matches on Small instances and outperforms published commercial Gurobi MIP solutions (Fanjul-Peyro et al., 2019) by `-6.46%` mean makespan across all 100 Large instances (`62` strict beats, `20` ties, `p = 1.088e-05`). All 164 explicit schedule certificates (`15,576` jobs, `13,353` setups) pass independent zero-shared-code verification with zero makespan drift and `15/15` hostile mutation rejections.

## 1. Problem Formulation and Blind Lower Bound
Given `n` jobs and `m` unrelated parallel machines with processing times `p[k, j] > 0` and asymmetric sequence-dependent setup times `s[k, i, j] >= 0` (`s[k, j, j] = 0`), we partition `{0..n-1}` into `m` ordered machine sequences minimizing `C_{max} = max_k C_k`. We establish a valid blind lower bound `LB = max(LB_1, LB_2)` where `LB_1 = max_j min_k p[k, j]` and `LB_2 = ceil((sum_j e_{first}(j) + sum_{smallest max(0, n-m)} (e_{follow}(j) - e_{first}(j))) / m)`, verified across 16 exhaustive Held-Karp exact checks and all 164 benchmark instances.

## 2. Algorithmic Architecture
1. **Exact `O(1)` Incremental Delta Calculus:** Removal, insertion, block-2 transfer, intra-machine `Swap`, and `Or-Opt(1..3)` deltas are evaluated in exact `O(1)` integer arithmetic (verified across `15,651` random self-test checks at `max_drift = 0`).
2. **Setup-Optimal Cross-Machine Swap (`N2*`):** Rather than rigid in-place swapping, swapping `u in M_{k1}` and `v in M_{k2}` evaluates exact optimal re-insertion of `v` anywhere in `M_{k1} \ {u}` and `u` anywhere in `M_{k2} \ {v}` with exact lower-bound pruning.
3. **Lexicographic Plateau Breaking & Asymmetric Intra-Machine Polish (`N4`):** Moves optimize `(C_{max}, n_{crit}, sum_k C_k^2)` to relieve secondary congestion, coupled with `Or-Opt(1..3)`, `Swap`, and `O(L)` prefix-sum asymmetric `2-Opt`.
4. **3-Machine Ejection Chains (`N5`):** When direct 2-machine moves stall on critical machine `k*`, `N5` searches compound cycles `k* -> k_2 -> k_3` that simultaneously lower all three machines strictly below `C_{max}` (`2,094,354` accepted cycles across the 164-instance Deep 8T run).
5. **Bottleneck-Biased Ruin-and-Recreate IG & Cooperative 8-Island Path-Relinking:** Adaptive destruction targets top bottleneck machines, followed by global min-`C_k` reconstruction, full `PRISM-VNS`, and Phase-2 machine-assignment path-relinking across 8 OpenMP islands.

## 3. Experimental Results
### 3.1 Equal-Time 1T Ablation (All 164 Instances)
- `PRISM_1T` vs `ECT-Setup`: `-24.30%` (`158W-6T-0L`, Wilcoxon `p = 5.523e-28`)
- `PRISM_1T` vs `IG_RelocOnly (1T)`: `-3.33%` (`88W-75T-1L`, Wilcoxon `p = 3.018e-16`)
- `PRISM_1T` vs `LS_NoIG (1T)`: `-6.09%` (`95W-69T-0L`, Wilcoxon `p = 1.277e-17`)

### 3.2 Deep 8T Scaling & External Commercial MIP Reference
| Scale `n` | Count | `ECT-Setup` | `IG_Reloc (1T)` | `LS_NoIG (1T)` | `PRISM_1T (0.25s)` | `PRISM_8T (0.60s)` | `Fanjul 2019 MIP` | `PRISM_8T` vs MIP | Beat/Tie MIP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n=6` | 16 | 96.69 | 80.25 | 80.25 | 80.25 | **80.25** | 80.25 | **+0.00%** | 16/16 (0 beats) |
| `n=8` | 16 | 127.69 | 105.56 | 105.56 | 105.56 | **105.56** | 105.56 | **+0.00%** | 16/16 (0 beats) |
| `n=10` | 16 | 159.94 | 129.38 | 129.38 | 129.38 | **129.38** | 129.38 | **+0.00%** | 16/16 (0 beats) |
| `n=12` | 16 | 179.56 | 150.25 | 150.19 | 150.19 | **150.19** | 151.12 | **-0.69%** | 16/16 (1 beats) |
| `n=50` | 20 | 73.50 | 46.35 | 49.25 | 45.55 | **44.10** | 45.20 | **-2.04%** | 20/20 (8 beats) |
| `n=100` | 20 | 121.60 | 89.00 | 96.55 | 84.50 | **80.75** | 86.95 | **-8.44%** | 19/20 (16 beats) |
| `n=150` | 20 | 156.35 | 127.50 | 135.55 | 119.30 | **113.00** | 119.70 | **-7.71%** | 17/20 (14 beats) |
| `n=200` | 20 | 192.05 | 164.90 | 167.20 | 153.00 | **146.40** | 153.60 | **-7.90%** | 13/20 (12 beats) |
| `n=250` | 20 | 224.55 | 199.10 | 197.60 | 183.35 | **176.25** | 180.25 | **-6.21%** | 13/20 (12 beats) |

## 4. Verification, Limitations, and Reproducibility
Every reported `PRISM_8T` makespan is backed by a persisted `.upmsp.sol` schedule certificate independently re-verified from strictly blind `.upmsp` inputs (`164/164` PASS, `15,576` jobs, `13,353` setups, `0` drift, `15/15` hostile mutations rejected). External Fanjul-Peyro (2019) Gurobi MIP makespans are used exclusively for post-hoc evaluation and reflect time-limited commercial MIP performance: `PRISM_8T` achieves `100%` match-or-beat on all `64/64` Small instances (including `I_12_4_S_1-99_1` at `120` vs `135`), all `20/20` `n=50` instances, and all `60/60` `m >= 20` Large instances, while conceding all `18/18` Large losses exclusively at high job-to-machine ratios (`n/m >= 10`, `m in {10, 15}`, `n in {100..250}`) under the strict `0.60s` time cap. All source code, SHA-256 manifests, verification tests, and certificates run locally with zero external solver dependencies and `$0.00` cloud spend.
