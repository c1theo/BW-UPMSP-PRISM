#if defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("no-avx")
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bw_upmsp {

struct Instance {
    int n = 0;
    int m = 0;
    std::vector<int> p; // p[k * n + j]
    std::vector<int> s; // s[(k * n + i) * n + j]

    inline int P(int k, int j) const noexcept { return p[static_cast<size_t>(k) * n + j]; }
    inline int S(int k, int i, int j) const noexcept {
        return s[(static_cast<size_t>(k) * n + i) * n + j];
    }
};

struct Schedule {
    std::vector<std::vector<int>> seq;
    std::vector<int> load;
    int cmax = 0;
    int n_crit = 0;
    int64_t sum_sq = 0;
};

struct SolveStats {
    int best_cmax = 0;
    int init_cmax = 0;
    int blind_lb = 0;
    int64_t iterations = 0;
    int64_t n1_moves = 0;
    int64_t n2_moves = 0;
    int64_t n3_moves = 0;
    int64_t n4_moves = 0;
    int64_t n5_ejection_moves = 0;
    int64_t pr_improvements = 0;
    double elapsed_sec = 0.0;
};

// Fast binary/ASCII integer reader
static bool load_blind_upmsp(const std::string& path, Instance& inst) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long fsz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsz <= 0) {
        std::fclose(f);
        return false;
    }
    std::string buf(static_cast<size_t>(fsz), '\0');
    size_t got = std::fread(buf.data(), 1, static_cast<size_t>(fsz), f);
    std::fclose(f);
    if (got != static_cast<size_t>(fsz)) return false;

    const char* cur = buf.data();
    const char* end = cur + buf.size();
    auto next_int = [&]() -> int {
        while (cur < end && static_cast<unsigned char>(*cur) <= ' ') ++cur;
        int sign = 1;
        if (cur < end && *cur == '-') {
            sign = -1;
            ++cur;
        }
        int val = 0;
        while (cur < end && *cur >= '0' && *cur <= '9') {
            val = val * 10 + (*cur - '0');
            ++cur;
        }
        return val * sign;
    };

    inst.n = next_int();
    inst.m = next_int();
    if (inst.n <= 0 || inst.m <= 0) return false;

    inst.p.resize(static_cast<size_t>(inst.m) * inst.n);
    for (int k = 0; k < inst.m; ++k) {
        for (int j = 0; j < inst.n; ++j) {
            inst.p[static_cast<size_t>(k) * inst.n + j] = next_int();
        }
    }
    inst.s.resize(static_cast<size_t>(inst.m) * inst.n * inst.n);
    for (int k = 0; k < inst.m; ++k) {
        for (int i = 0; i < inst.n; ++i) {
            for (int j = 0; j < inst.n; ++j) {
                inst.s[(static_cast<size_t>(k) * inst.n + i) * inst.n + j] = next_int();
            }
        }
    }
    return true;
}

static int compute_blind_lb(const Instance& inst) {
    const int n = inst.n;
    const int m = inst.m;
    int lb1 = 0;
    int64_t sum_first = 0;
    std::vector<int> deltas(n, 0);
    for (int j = 0; j < n; ++j) {
        int best_p = std::numeric_limits<int>::max();
        int best_f = std::numeric_limits<int>::max();
        for (int k = 0; k < m; ++k) {
            int pkj = inst.P(k, j);
            if (pkj < best_p) best_p = pkj;
            int min_in = (n > 1) ? std::numeric_limits<int>::max() : 0;
            for (int i = 0; i < n; ++i) {
                if (i == j) continue;
                int sv = inst.S(k, i, j);
                if (sv < min_in) min_in = sv;
            }
            if (pkj + min_in < best_f) best_f = pkj + min_in;
        }
        if (best_p > lb1) lb1 = best_p;
        sum_first += best_p;
        deltas[j] = best_f - best_p;
    }
    std::sort(deltas.begin(), deltas.end());
    int followers = std::max(0, n - m);
    int64_t w_min = sum_first;
    for (int i = 0; i < followers; ++i) w_min += deltas[i];
    int lb2 = static_cast<int>((w_min + m - 1) / m);
    return std::max(lb1, lb2);
}

static int eval_machine_full(const Instance& inst, int k, const std::vector<int>& seq) {
    const int len = static_cast<int>(seq.size());
    if (len == 0) return 0;
    int load = inst.P(k, seq[0]);
    for (int t = 1; t < len; ++t) {
        load += inst.S(k, seq[t - 1], seq[t]) + inst.P(k, seq[t]);
    }
    return load;
}

static void recompute_metrics(Schedule& sc) {
    int mx = 0;
    int cnt = 0;
    int64_t sq = 0;
    for (int ld : sc.load) {
        if (ld > mx) {
            mx = ld;
            cnt = 1;
        } else if (ld == mx) {
            ++cnt;
        }
        sq += static_cast<int64_t>(ld) * ld;
    }
    sc.cmax = mx;
    sc.n_crit = cnt;
    sc.sum_sq = sq;
}


// =========================================================================
// Exact O(1) Incremental Move Calculus
// =========================================================================

// Exact O(1) delta to C[k] when removing seq[pos]
static inline int rem_delta(const Instance& inst, int k, const std::vector<int>& seq, int pos) noexcept {
    const int len = static_cast<int>(seq.size());
    const int u = seq[pos];
    int d = -inst.P(k, u);
    if (pos > 0) d -= inst.S(k, seq[pos - 1], u);
    if (pos + 1 < len) d -= inst.S(k, u, seq[pos + 1]);
    if (pos > 0 && pos + 1 < len) d += inst.S(k, seq[pos - 1], seq[pos + 1]);
    return d;
}

// Exact O(1) delta to C[k] when inserting job u at index pos (0..len)
static inline int ins_delta(const Instance& inst, int k, const std::vector<int>& seq, int pos, int u) noexcept {
    const int len = static_cast<int>(seq.size());
    int d = inst.P(k, u);
    if (pos > 0) d += inst.S(k, seq[pos - 1], u);
    if (pos < len) d += inst.S(k, u, seq[pos]);
    if (pos > 0 && pos < len) d -= inst.S(k, seq[pos - 1], seq[pos]);
    return d;
}

// Exact O(1) delta to C[k] when replacing seq[pos] with job v
// plus optimal re-insertion of v anywhere in (seq \ {seq[pos]}).
// Returns {best_total_delta, best_ins_pos_in_shortened_seq}.
static inline std::pair<int, int> best_replace_reinsert_delta(
    const Instance& inst, int k, const std::vector<int>& seq, int rem_pos, int v
) noexcept {
    const int len = static_cast<int>(seq.size());
    const int d_rem = rem_delta(inst, k, seq, rem_pos);
    const int len_s = len - 1;
    int best_ins = std::numeric_limits<int>::max();
    int best_pos = 0;
    const int pkv = inst.P(k, v);
    for (int pos = 0; pos <= len_s; ++pos) {
        int prev_j = (pos > 0) ? seq[(pos - 1 < rem_pos) ? (pos - 1) : pos] : -1;
        int next_j = (pos < len_s) ? seq[(pos < rem_pos) ? pos : (pos + 1)] : -1;
        int d = pkv;
        if (prev_j >= 0) d += inst.S(k, prev_j, v);
        if (next_j >= 0) d += inst.S(k, v, next_j);
        if (prev_j >= 0 && next_j >= 0) d -= inst.S(k, prev_j, next_j);
        if (d < best_ins) {
            best_ins = d;
            best_pos = pos;
        }
    }
    return {d_rem + best_ins, best_pos};
}

// Exact O(1) delta to C[k] when swapping seq[i] and seq[j] on same machine k (i < j)
static inline int swap_same_delta(const Instance& inst, int k, const std::vector<int>& seq, int i, int j) noexcept {
    const int len = static_cast<int>(seq.size());
    const int u = seq[i];
    const int v = seq[j];
    int d = 0;
    if (j == i + 1) {
        if (i > 0) d += inst.S(k, seq[i - 1], v) - inst.S(k, seq[i - 1], u);
        d += inst.S(k, v, u) - inst.S(k, u, v);
        if (j + 1 < len) d += inst.S(k, u, seq[j + 1]) - inst.S(k, v, seq[j + 1]);
    } else {
        if (i > 0) d += inst.S(k, seq[i - 1], v) - inst.S(k, seq[i - 1], u);
        d += inst.S(k, v, seq[i + 1]) - inst.S(k, u, seq[i + 1]);
        d += inst.S(k, seq[j - 1], u) - inst.S(k, seq[j - 1], v);
        if (j + 1 < len) d += inst.S(k, u, seq[j + 1]) - inst.S(k, v, seq[j + 1]);
    }
    return d;
}

// Exact O(1) delta to C[k] when removing contiguous block [pos .. pos+b-1]
// where internal_cost = sum_{t=0..b-1} P(k, seq[pos+t]) + sum_{t=0..b-2} S(k, seq[pos+t], seq[pos+t+1])
static inline int block_rem_delta(
    const Instance& inst, int k, const std::vector<int>& seq, int pos, int b, int internal_cost
) noexcept {
    const int len = static_cast<int>(seq.size());
    int d = -internal_cost;
    if (pos > 0) d -= inst.S(k, seq[pos - 1], seq[pos]);
    if (pos + b < len) d -= inst.S(k, seq[pos + b - 1], seq[pos + b]);
    if (pos > 0 && pos + b < len) d += inst.S(k, seq[pos - 1], seq[pos + b]);
    return d;
}

// Exact O(1) delta to C[k] when inserting block (first_j .. last_j) of cost internal_cost at pos (0..len)
static inline int block_ins_delta(
    const Instance& inst, int k, const std::vector<int>& seq, int pos, int first_j, int last_j, int internal_cost
) noexcept {
    const int len = static_cast<int>(seq.size());
    int d = internal_cost;
    if (pos > 0) d += inst.S(k, seq[pos - 1], first_j);
    if (pos < len) d += inst.S(k, last_j, seq[pos]);
    if (pos > 0 && pos < len) d -= inst.S(k, seq[pos - 1], seq[pos]);
    return d;
}

// Exact delta for intra-machine Or-Opt: move contiguous block [i .. i+b-1] to be inserted
// right before index dst (in the ORIGINAL sequence indexing: dst <= i or dst >= i+b).
static inline int or_opt_intra_delta(
    const Instance& inst, int k, const std::vector<int>& seq, int i, int b, int dst
) noexcept {
    const int len = static_cast<int>(seq.size());
    if (dst == i || dst == i + b) return 0;
    const int first_j = seq[i];
    const int last_j = seq[i + b - 1];
    int d = 0;
    // Break arcs around block [i..i+b-1]
    if (i > 0) d -= inst.S(k, seq[i - 1], first_j);
    if (i + b < len) d -= inst.S(k, last_j, seq[i + b]);
    if (i > 0 && i + b < len) d += inst.S(k, seq[i - 1], seq[i + b]);
    // Insert block before dst (dst is not in (i, i+b))
    if (dst > 0) d += inst.S(k, seq[dst - 1], first_j);
    if (dst < len) d += inst.S(k, last_j, seq[dst]);
    if (dst > 0 && dst < len) d -= inst.S(k, seq[dst - 1], seq[dst]);
    return d;
}

// Apply intra-machine Or-Opt move [i..i+b-1] to before dst
static void apply_or_opt_intra(std::vector<int>& seq, int i, int b, int dst) {
    int tmp[3];
    for (int t = 0; t < b; ++t) tmp[t] = seq[i + t];
    if (dst < i) {
        for (int p = i - 1; p >= dst; --p) seq[p + b] = seq[p];
        for (int t = 0; t < b; ++t) seq[dst + t] = tmp[t];
    } else {
        // dst > i + b
        int shift = dst - (i + b);
        for (int p = 0; p < shift; ++p) seq[i + p] = seq[i + b + p];
        int ins = dst - b;
        for (int t = 0; t < b; ++t) seq[ins + t] = tmp[t];
    }
}

// =========================================================================
// Intra-Machine Asymmetric TSP Local Search (N4: Or-Opt(1..3) + Swap + 2-Opt)
// =========================================================================
static int polish_single_machine(const Instance& inst, int k, std::vector<int>& seq, int& load) {
    int moves = 0;
    const int len = static_cast<int>(seq.size());
    if (len <= 1) return 0;

    bool improved = true;
    while (improved) {
        improved = false;
        // 1. Or-Opt (b = 1, 2, 3) best-improving pass
        for (int b = 1; b <= 3 && b < len; ++b) {
            int best_d = 0;
            int best_i = -1, best_dst = -1;
            for (int i = 0; i + b <= len; ++i) {
                for (int dst = 0; dst <= len; ++dst) {
                    if (dst >= i && dst <= i + b) continue;
                    int d = or_opt_intra_delta(inst, k, seq, i, b, dst);
                    if (d < best_d) {
                        best_d = d;
                        best_i = i;
                        best_dst = dst;
                    }
                }
            }
            if (best_d < 0) {
                apply_or_opt_intra(seq, best_i, b, best_dst);
                load += best_d;
                ++moves;
                improved = true;
            }
        }
        // 2. Intra-machine Swap(1, 1)
        {
            int best_d = 0, best_i = -1, best_j = -1;
            for (int i = 0; i < len - 1; ++i) {
                for (int j = i + 1; j < len; ++j) {
                    int d = swap_same_delta(inst, k, seq, i, j);
                    if (d < best_d) {
                        best_d = d;
                        best_i = i;
                        best_j = j;
                    }
                }
            }
            if (best_d < 0) {
                std::swap(seq[best_i], seq[best_j]);
                load += best_d;
                ++moves;
                improved = true;
            }
        }
        // 3. Asymmetric 2-Opt reversal using O(len) prefix sums
        if (len >= 3) {
            std::vector<int> fwd(len, 0), rev(len, 0);
            for (int t = 1; t < len; ++t) {
                fwd[t] = fwd[t - 1] + inst.S(k, seq[t - 1], seq[t]);
                rev[t] = rev[t - 1] + inst.S(k, seq[t], seq[t - 1]);
            }
            int best_d = 0, best_i = -1, best_j = -1;
            for (int i = 0; i < len - 1; ++i) {
                for (int j = i + 2; j < len; ++j) {
                    int old_seg = fwd[j] - fwd[i];
                    int new_seg = rev[j] - rev[i];
                    int d = new_seg - old_seg;
                    if (i > 0) d += inst.S(k, seq[i - 1], seq[j]) - inst.S(k, seq[i - 1], seq[i]);
                    if (j + 1 < len) d += inst.S(k, seq[i], seq[j + 1]) - inst.S(k, seq[j], seq[j + 1]);
                    if (d < best_d) {
                        best_d = d;
                        best_i = i;
                        best_j = j;
                    }
                }
            }
            if (best_d < 0) {
                std::reverse(seq.begin() + best_i, seq.begin() + best_j + 1);
                load += best_d;
                ++moves;
                improved = true;
            }
        }
    }
    return moves;
}

// =========================================================================
// Constructive Heuristics
// =========================================================================

// Setup-aware Earliest Completion Time (ECT-Setup): deterministic baseline
// Also supports randomized/regret/LPT variants via mode flag.
static Schedule construct_schedule(const Instance& inst, int variant, std::mt19937_64& rng) {
    const int n = inst.n;
    const int m = inst.m;
    Schedule sc;
    sc.seq.assign(m, {});
    sc.load.assign(m, 0);

    std::vector<int> jobs(n);
    std::iota(jobs.begin(), jobs.end(), 0);

    if (variant == 0) {
        // Deterministic ECT-Setup: at each step pick the (job, machine, pos) with minimum completion time
        std::vector<uint8_t> used(n, 0);
        for (int step = 0; step < n; ++step) {
            int best_c = std::numeric_limits<int>::max();
            int best_d = std::numeric_limits<int>::max();
            int best_j = -1, best_k = -1, best_pos = 0;
            for (int j = 0; j < n; ++j) {
                if (used[j]) continue;
                for (int k = 0; k < m; ++k) {
                    const auto& sq = sc.seq[k];
                    int len = static_cast<int>(sq.size());
                    // Check best insertion position on machine k (exact O(len))
                    int best_local_d = std::numeric_limits<int>::max();
                    int best_local_p = len;
                    for (int pos = 0; pos <= len; ++pos) {
                        int d = ins_delta(inst, k, sq, pos, j);
                        if (d < best_local_d) {
                            best_local_d = d;
                            best_local_p = pos;
                        }
                    }
                    int cand_c = sc.load[k] + best_local_d;
                    if (cand_c < best_c || (cand_c == best_c && best_local_d < best_d)) {
                        best_c = cand_c;
                        best_d = best_local_d;
                        best_j = j;
                        best_k = k;
                        best_pos = best_local_p;
                    }
                }
            }
            sc.seq[best_k].insert(sc.seq[best_k].begin() + best_pos, best_j);
            sc.load[best_k] += best_d;
            used[best_j] = 1;
        }
    } else if (variant == 1) {
        // LPT on min_k p[k][j] descending, then exact best-C_k insertion
        std::vector<int> min_p(n, 0);
        for (int j = 0; j < n; ++j) {
            int mp = std::numeric_limits<int>::max();
            for (int k = 0; k < m; ++k) mp = std::min(mp, inst.P(k, j));
            min_p[j] = mp;
        }
        std::sort(jobs.begin(), jobs.end(), [&](int a, int b) {
            return min_p[a] != min_p[b] ? min_p[a] > min_p[b] : a < b;
        });
        for (int j : jobs) {
            int best_c = std::numeric_limits<int>::max();
            int best_d = std::numeric_limits<int>::max();
            int best_k = 0, best_pos = 0;
            for (int k = 0; k < m; ++k) {
                const auto& sq = sc.seq[k];
                int len = static_cast<int>(sq.size());
                for (int pos = 0; pos <= len; ++pos) {
                    int d = ins_delta(inst, k, sq, pos, j);
                    int cand_c = sc.load[k] + d;
                    if (cand_c < best_c || (cand_c == best_c && d < best_d)) {
                        best_c = cand_c;
                        best_d = d;
                        best_k = k;
                        best_pos = pos;
                    }
                }
            }
            sc.seq[best_k].insert(sc.seq[best_k].begin() + best_pos, j);
            sc.load[best_k] += best_d;
        }
    } else if (variant == 2) {
        // Regret-2 ordering: prioritize jobs with largest gap between 2nd-best and best machine
        std::vector<int> regret(n, 0);
        for (int j = 0; j < n; ++j) {
            int b1 = std::numeric_limits<int>::max(), b2 = std::numeric_limits<int>::max();
            for (int k = 0; k < m; ++k) {
                int v = inst.P(k, j);
                if (v < b1) {
                    b2 = b1;
                    b1 = v;
                } else if (v < b2) {
                    b2 = v;
                }
            }
            regret[j] = (m > 1 ? b2 - b1 : b1);
        }
        std::sort(jobs.begin(), jobs.end(), [&](int a, int b) {
            return regret[a] != regret[b] ? regret[a] > regret[b] : a < b;
        });
        for (int j : jobs) {
            int best_c = std::numeric_limits<int>::max();
            int best_d = std::numeric_limits<int>::max();
            int best_k = 0, best_pos = 0;
            for (int k = 0; k < m; ++k) {
                const auto& sq = sc.seq[k];
                int len = static_cast<int>(sq.size());
                for (int pos = 0; pos <= len; ++pos) {
                    int d = ins_delta(inst, k, sq, pos, j);
                    int cand_c = sc.load[k] + d;
                    if (cand_c < best_c || (cand_c == best_c && d < best_d)) {
                        best_c = cand_c;
                        best_d = d;
                        best_k = k;
                        best_pos = pos;
                    }
                }
            }
            sc.seq[best_k].insert(sc.seq[best_k].begin() + best_pos, j);
            sc.load[best_k] += best_d;
        }
    } else {
        // Randomized shuffle order + exact best-C_k insertion
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (int j : jobs) {
            int best_c = std::numeric_limits<int>::max();
            int best_d = std::numeric_limits<int>::max();
            int best_k = 0, best_pos = 0;
            for (int k = 0; k < m; ++k) {
                const auto& sq = sc.seq[k];
                int len = static_cast<int>(sq.size());
                for (int pos = 0; pos <= len; ++pos) {
                    int d = ins_delta(inst, k, sq, pos, j);
                    int cand_c = sc.load[k] + d;
                    if (cand_c < best_c || (cand_c == best_c && d < best_d)) {
                        best_c = cand_c;
                        best_d = d;
                        best_k = k;
                        best_pos = pos;
                    }
                }
            }
            sc.seq[best_k].insert(sc.seq[best_k].begin() + best_pos, j);
            sc.load[best_k] += best_d;
        }
    }
    recompute_metrics(sc);
    return sc;
}

// Compare two 2-machine moves modifying k1 (load l1 -> nl1) and k2 (load l2 -> nl2)
// when k1 is a critical machine (l1 == cmax).
// Returns > 0 if move is a strict lexicographic improvement on (max_pair_beats_cmax, sum_sq_reduction).
static inline bool is_better_pair_move(
    int cmax, int l1, int l2, int nl1, int nl2, bool allow_sum_sq,
    int& out_tier, int64_t& out_score
) noexcept {
    int new_max = std::max(nl1, nl2);
    if (new_max < cmax) {
        // Strictly reduces critical machine k1 below cmax AND keeps k2 below cmax!
        out_tier = 2;
        int64_t old_sq = static_cast<int64_t>(l1) * l1 + static_cast<int64_t>(l2) * l2;
        int64_t new_sq = static_cast<int64_t>(nl1) * nl1 + static_cast<int64_t>(nl2) * nl2;
        // Prefer lower new_max first, then lower sum_sq
        out_score = static_cast<int64_t>(cmax - new_max) * 1000000000LL + (old_sq - new_sq);
        return true;
    }
    if (allow_sum_sq && new_max == cmax) {
        int64_t old_sq = static_cast<int64_t>(l1) * l1 + static_cast<int64_t>(l2) * l2;
        int64_t new_sq = static_cast<int64_t>(nl1) * nl1 + static_cast<int64_t>(nl2) * nl2;
        // Require strictly reducing sum_sq AND not creating an extra critical machine
        int old_crit = (l1 == cmax ? 1 : 0) + (l2 == cmax ? 1 : 0);
        int new_crit = (nl1 == cmax ? 1 : 0) + (nl2 == cmax ? 1 : 0);
        if (new_crit < old_crit || (new_crit == old_crit && new_sq < old_sq)) {
            out_tier = (new_crit < old_crit) ? 1 : 0;
            out_score = old_sq - new_sq;
            return true;
        }
    }
    return false;
}

// =========================================================================
// N1: Critical-Machine Single-Job Relocation (Exact O(1) Delta)
// =========================================================================
static bool ls_n1_relocate(
    const Instance& inst, Schedule& sc, bool allow_sum_sq, SolveStats& stats
) {
    const int m = inst.m;
    bool any_improved = false;
    while (true) {
        int cmax = sc.cmax;
        int best_tier = -1;
        int64_t best_score = std::numeric_limits<int64_t>::min();
        int bk1 = -1, bp1 = -1, bk2 = -1, bp2 = -1, bd1 = 0, bd2 = 0;

        for (int k1 = 0; k1 < m; ++k1) {
            if (sc.load[k1] != cmax) continue;
            const auto& seq1 = sc.seq[k1];
            int len1 = static_cast<int>(seq1.size());
            for (int p1 = 0; p1 < len1; ++p1) {
                int u = seq1[p1];
                int d1 = rem_delta(inst, k1, seq1, p1);
                int nl1 = sc.load[k1] + d1;
                if (nl1 > cmax) continue;
                for (int k2 = 0; k2 < m; ++k2) {
                    if (k2 == k1) continue;
                    // Quick lower bound skip: if load[k2] + P(k2, u) > cmax, skip!
                    if (sc.load[k2] + inst.P(k2, u) > cmax) continue;
                    const auto& seq2 = sc.seq[k2];
                    int len2 = static_cast<int>(seq2.size());
                    for (int p2 = 0; p2 <= len2; ++p2) {
                        int d2 = ins_delta(inst, k2, seq2, p2, u);
                        int nl2 = sc.load[k2] + d2;
                        if (nl2 > cmax) continue;
                        int tier = -1;
                        int64_t score = 0;
                        if (is_better_pair_move(cmax, sc.load[k1], sc.load[k2], nl1, nl2, allow_sum_sq, tier, score)) {
                            if (tier > best_tier || (tier == best_tier && score > best_score)) {
                                best_tier = tier;
                                best_score = score;
                                bk1 = k1;
                                bp1 = p1;
                                bk2 = k2;
                                bp2 = p2;
                                bd1 = d1;
                                bd2 = d2;
                            }
                        }
                    }
                }
            }
        }
        if (bk1 < 0) break;
        int u = sc.seq[bk1][bp1];
        sc.seq[bk1].erase(sc.seq[bk1].begin() + bp1);
        sc.seq[bk2].insert(sc.seq[bk2].begin() + bp2, u);
        sc.load[bk1] += bd1;
        sc.load[bk2] += bd2;
        recompute_metrics(sc);
        ++stats.n1_moves;
        any_improved = true;
    }
    return any_improved;
}

// =========================================================================
// N2*: Critical-Machine Setup-Optimal Cross-Swap(1,1) (Exact Best Re-Insertion)
// =========================================================================
static bool ls_n2_swap(
    const Instance& inst, Schedule& sc, bool allow_sum_sq, SolveStats& stats
) {
    const int m = inst.m;
    int cmax = sc.cmax;
    int best_tier = -1;
    int64_t best_score = std::numeric_limits<int64_t>::min();
    int bk1 = -1, bp1 = -1, bins1 = -1, bk2 = -1, bp2 = -1, bins2 = -1, bd1 = 0, bd2 = 0;

    for (int k1 = 0; k1 < m; ++k1) {
        if (sc.load[k1] != cmax) continue;
        const auto& seq1 = sc.seq[k1];
        int len1 = static_cast<int>(seq1.size());
        for (int p1 = 0; p1 < len1; ++p1) {
            int u = seq1[p1];
            int d1_rem = rem_delta(inst, k1, seq1, p1);
            int base1 = sc.load[k1] + d1_rem;
            for (int k2 = 0; k2 < m; ++k2) {
                if (k2 == k1) continue;
                const auto& seq2 = sc.seq[k2];
                int len2 = static_cast<int>(seq2.size());
                for (int p2 = 0; p2 < len2; ++p2) {
                    int v = seq2[p2];
                    // Quick exact lower bound prune before scanning positions
                    if (base1 + inst.P(k1, v) > cmax) continue;
                    int d2_rem = rem_delta(inst, k2, seq2, p2);
                    if (sc.load[k2] + d2_rem + inst.P(k2, u) > cmax) continue;

                    auto [d1, ins1] = best_replace_reinsert_delta(inst, k1, seq1, p1, v);
                    int nl1 = sc.load[k1] + d1;
                    if (nl1 > cmax) continue;
                    auto [d2, ins2] = best_replace_reinsert_delta(inst, k2, seq2, p2, u);
                    int nl2 = sc.load[k2] + d2;
                    if (nl2 > cmax) continue;

                    int tier = -1;
                    int64_t score = 0;
                    if (is_better_pair_move(cmax, sc.load[k1], sc.load[k2], nl1, nl2, allow_sum_sq, tier, score)) {
                        if (tier > best_tier || (tier == best_tier && score > best_score)) {
                            best_tier = tier;
                            best_score = score;
                            bk1 = k1;
                            bp1 = p1;
                            bins1 = ins1;
                            bk2 = k2;
                            bp2 = p2;
                            bins2 = ins2;
                            bd1 = d1;
                            bd2 = d2;
                        }
                    }
                }
            }
        }
    }
    if (bk1 < 0) return false;
    int u = sc.seq[bk1][bp1];
    int v = sc.seq[bk2][bp2];
    sc.seq[bk1].erase(sc.seq[bk1].begin() + bp1);
    sc.seq[bk1].insert(sc.seq[bk1].begin() + bins1, v);
    sc.seq[bk2].erase(sc.seq[bk2].begin() + bp2);
    sc.seq[bk2].insert(sc.seq[bk2].begin() + bins2, u);
    sc.load[bk1] += bd1;
    sc.load[bk2] += bd2;
    recompute_metrics(sc);
    ++stats.n2_moves;
    return true;
}

// =========================================================================
// N3: Critical-Machine Contiguous Block-2 Transfer (Exact O(1) Delta)
// =========================================================================
static bool ls_n3_block2(
    const Instance& inst, Schedule& sc, bool allow_sum_sq, SolveStats& stats
) {
    const int m = inst.m;
    int cmax = sc.cmax;
    int best_tier = -1;
    int64_t best_score = std::numeric_limits<int64_t>::min();
    int bk1 = -1, bp1 = -1, bk2 = -1, bp2 = -1, bd1 = 0, bd2 = 0;
    bool best_flip = false;

    for (int k1 = 0; k1 < m; ++k1) {
        if (sc.load[k1] != cmax) continue;
        const auto& seq1 = sc.seq[k1];
        int len1 = static_cast<int>(seq1.size());
        for (int p1 = 0; p1 + 2 <= len1; ++p1) {
            int u = seq1[p1], v = seq1[p1 + 1];
            int int1 = inst.P(k1, u) + inst.S(k1, u, v) + inst.P(k1, v);
            int d1 = block_rem_delta(inst, k1, seq1, p1, 2, int1);
            int nl1 = sc.load[k1] + d1;
            if (nl1 > cmax) continue;
            for (int k2 = 0; k2 < m; ++k2) {
                if (k2 == k1) continue;
                int int2_fwd = inst.P(k2, u) + inst.S(k2, u, v) + inst.P(k2, v);
                int int2_rev = inst.P(k2, v) + inst.S(k2, v, u) + inst.P(k2, u);
                if (sc.load[k2] + std::min(int2_fwd, int2_rev) > cmax) continue;
                const auto& seq2 = sc.seq[k2];
                int len2 = static_cast<int>(seq2.size());
                for (int p2 = 0; p2 <= len2; ++p2) {
                    // Forward (u, v)
                    int d2f = block_ins_delta(inst, k2, seq2, p2, u, v, int2_fwd);
                    int nl2f = sc.load[k2] + d2f;
                    if (nl2f <= cmax) {
                        int tier = -1;
                        int64_t score = 0;
                        if (is_better_pair_move(cmax, sc.load[k1], sc.load[k2], nl1, nl2f, allow_sum_sq, tier, score)) {
                            if (tier > best_tier || (tier == best_tier && score > best_score)) {
                                best_tier = tier;
                                best_score = score;
                                bk1 = k1;
                                bp1 = p1;
                                bk2 = k2;
                                bp2 = p2;
                                bd1 = d1;
                                bd2 = d2f;
                                best_flip = false;
                            }
                        }
                    }
                    // Reversed (v, u)
                    int d2r = block_ins_delta(inst, k2, seq2, p2, v, u, int2_rev);
                    int nl2r = sc.load[k2] + d2r;
                    if (nl2r <= cmax) {
                        int tier = -1;
                        int64_t score = 0;
                        if (is_better_pair_move(cmax, sc.load[k1], sc.load[k2], nl1, nl2r, allow_sum_sq, tier, score)) {
                            if (tier > best_tier || (tier == best_tier && score > best_score)) {
                                best_tier = tier;
                                best_score = score;
                                bk1 = k1;
                                bp1 = p1;
                                bk2 = k2;
                                bp2 = p2;
                                bd1 = d1;
                                bd2 = d2r;
                                best_flip = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if (bk1 < 0) return false;
    int u = sc.seq[bk1][bp1];
    int v = sc.seq[bk1][bp1 + 1];
    sc.seq[bk1].erase(sc.seq[bk1].begin() + bp1, sc.seq[bk1].begin() + bp1 + 2);
    if (!best_flip) {
        sc.seq[bk2].insert(sc.seq[bk2].begin() + bp2, v);
        sc.seq[bk2].insert(sc.seq[bk2].begin() + bp2, u);
    } else {
        sc.seq[bk2].insert(sc.seq[bk2].begin() + bp2, u);
        sc.seq[bk2].insert(sc.seq[bk2].begin() + bp2, v);
    }
    sc.load[bk1] += bd1;
    sc.load[bk2] += bd2;
    recompute_metrics(sc);
    ++stats.n3_moves;
    return true;
}

// =========================================================================
// N5: 3-Machine Ejection Chain (k* -> k2 -> k3) Breaking Single-Move Barriers
// =========================================================================
static bool ls_n5_ejection_chain(const Instance& inst, Schedule& sc, SolveStats& stats) {
    const int m = inst.m;
    if (m < 3) return false;
    const int cmax = sc.cmax;

    // Find a critical machine k1
    int k1 = -1;
    for (int k = 0; k < m; ++k) {
        if (sc.load[k] == cmax) {
            k1 = k;
            break;
        }
    }
    if (k1 < 0) return false;

    // Order candidate k3 target machines by ascending load (most slack first)
    std::vector<int> slack_order(m);
    std::iota(slack_order.begin(), slack_order.end(), 0);
    std::sort(slack_order.begin(), slack_order.end(), [&](int a, int b) {
        return sc.load[a] < sc.load[b];
    });
    int max_k3_try = std::min(m, 8);

    const auto& seq1 = sc.seq[k1];
    int len1 = static_cast<int>(seq1.size());
    for (int p1 = 0; p1 < len1; ++p1) {
        int u = seq1[p1];
        int d1 = rem_delta(inst, k1, seq1, p1);
        if (sc.load[k1] + d1 >= cmax) continue;

        for (int k2 = 0; k2 < m; ++k2) {
            if (k2 == k1 || sc.seq[k2].empty()) continue;
            // Find best insertion position for u on k2
            const auto& seq2 = sc.seq[k2];
            int len2 = static_cast<int>(seq2.size());
            int best_d2_ins = std::numeric_limits<int>::max();
            int best_p2_ins = 0;
            for (int p2 = 0; p2 <= len2; ++p2) {
                int d2 = ins_delta(inst, k2, seq2, p2, u);
                if (d2 < best_d2_ins) {
                    best_d2_ins = d2;
                    best_p2_ins = p2;
                }
            }
            int mid_load2 = sc.load[k2] + best_d2_ins;
            // If mid_load2 < cmax, N1 would already have caught it; focus on overflow k2
            if (mid_load2 < cmax) continue;
            int excess = mid_load2 - (cmax - 1);
            // Quick bound: if excess is huge, unlikely a single removal fixes it
            if (excess > 250) continue;

            // Construct temporary seq2_tmp with u inserted at best_p2_ins
            std::vector<int> seq2_tmp;
            seq2_tmp.reserve(len2 + 1);
            for (int t = 0; t < best_p2_ins; ++t) seq2_tmp.push_back(seq2[t]);
            seq2_tmp.push_back(u);
            for (int t = best_p2_ins; t < len2; ++t) seq2_tmp.push_back(seq2[t]);

            int len2t = len2 + 1;
            for (int q2 = 0; q2 < len2t; ++q2) {
                if (q2 == best_p2_ins) continue; // Don't eject u right back
                int v = seq2_tmp[q2];
                int d2_rem = rem_delta(inst, k2, seq2_tmp, q2);
                if (mid_load2 + d2_rem >= cmax) continue;

                // Try inserting v onto a slack machine k3
                for (int idx3 = 0; idx3 < max_k3_try; ++idx3) {
                    int k3 = slack_order[idx3];
                    if (k3 == k1 || k3 == k2) continue;
                    if (sc.load[k3] + inst.P(k3, v) >= cmax) continue;
                    const auto& seq3 = sc.seq[k3];
                    int len3 = static_cast<int>(seq3.size());
                    for (int p3 = 0; p3 <= len3; ++p3) {
                        int d3 = ins_delta(inst, k3, seq3, p3, v);
                        if (sc.load[k3] + d3 < cmax) {
                            // Apply valid 3-machine ejection cycle!
                            sc.seq[k1].erase(sc.seq[k1].begin() + p1);
                            sc.load[k1] += d1;
                            seq2_tmp.erase(seq2_tmp.begin() + q2);
                            sc.seq[k2] = std::move(seq2_tmp);
                            sc.load[k2] = mid_load2 + d2_rem;
                            sc.seq[k3].insert(sc.seq[k3].begin() + p3, v);
                            sc.load[k3] += d3;
                            recompute_metrics(sc);
                            ++stats.n5_ejection_moves;
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

// =========================================================================
// Full PRISM-VNS Local Search (N4 + N1 + N2 + N3 + optional N5)
// =========================================================================
static void run_prism_vns(
    const Instance& inst, Schedule& sc, bool use_ejection, bool allow_sum_sq, SolveStats& stats
) {
    // Initial intra-machine ATSP polish on all machines
    for (int k = 0; k < inst.m; ++k) {
        stats.n4_moves += polish_single_machine(inst, k, sc.seq[k], sc.load[k]);
    }
    recompute_metrics(sc);

    int guard = 0;
    const int max_outer = 250;
    while (guard++ < max_outer) {
        if (ls_n1_relocate(inst, sc, allow_sum_sq, stats)) {
            for (int k = 0; k < inst.m; ++k) {
                if (sc.load[k] >= sc.cmax - 15) {
                    stats.n4_moves += polish_single_machine(inst, k, sc.seq[k], sc.load[k]);
                }
            }
            recompute_metrics(sc);
            continue;
        }
        if (ls_n2_swap(inst, sc, allow_sum_sq, stats)) {
            for (int k = 0; k < inst.m; ++k) {
                if (sc.load[k] >= sc.cmax - 15) {
                    stats.n4_moves += polish_single_machine(inst, k, sc.seq[k], sc.load[k]);
                }
            }
            recompute_metrics(sc);
            continue;
        }
        if (ls_n3_block2(inst, sc, allow_sum_sq, stats)) {
            for (int k = 0; k < inst.m; ++k) {
                if (sc.load[k] >= sc.cmax - 15) {
                    stats.n4_moves += polish_single_machine(inst, k, sc.seq[k], sc.load[k]);
                }
            }
            recompute_metrics(sc);
            continue;
        }
        if (use_ejection && ls_n5_ejection_chain(inst, sc, stats)) {
            for (int k = 0; k < inst.m; ++k) {
                if (sc.load[k] >= sc.cmax - 15) {
                    stats.n4_moves += polish_single_machine(inst, k, sc.seq[k], sc.load[k]);
                }
            }
            recompute_metrics(sc);
            continue;
        }
        break;
    }
}

// =========================================================================
// Bottleneck-Biased Ruin-and-Recreate Iterated Greedy Perturbation
// =========================================================================
static void ruin_and_recreate(
    const Instance& inst, Schedule& sc, int d_jobs, bool bottleneck_bias, std::mt19937_64& rng
) {
    const int n = inst.n;
    const int m = inst.m;
    int d = std::min(d_jobs, std::max(2, n - 1));
    std::vector<int> removed;
    removed.reserve(d);

    // 1. Destroy d jobs
    if (bottleneck_bias) {
        // Take ~half from top-2 bottleneck machines, rest uniformly random
        int d_crit = std::max(1, d / 2);
        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return sc.load[a] > sc.load[b];
        });
        int top_k = std::min(m, 3);
        for (int t = 0; t < d_crit; ++t) {
            int k = order[t % top_k];
            if (sc.seq[k].empty()) continue;
            int pos = static_cast<int>(rng() % sc.seq[k].size());
            int u = sc.seq[k][pos];
            sc.load[k] += rem_delta(inst, k, sc.seq[k], pos);
            sc.seq[k].erase(sc.seq[k].begin() + pos);
            removed.push_back(u);
        }
    }
    while (static_cast<int>(removed.size()) < d) {
        int k = static_cast<int>(rng() % m);
        if (sc.seq[k].empty()) continue;
        int pos = static_cast<int>(rng() % sc.seq[k].size());
        int u = sc.seq[k][pos];
        sc.load[k] += rem_delta(inst, k, sc.seq[k], pos);
        sc.seq[k].erase(sc.seq[k].begin() + pos);
        removed.push_back(u);
    }

    // 2. Reconstruct: shuffle removed jobs and insert each at exact globally minimum C_new(k)
    std::shuffle(removed.begin(), removed.end(), rng);
    for (int u : removed) {
        int best_c = std::numeric_limits<int>::max();
        int best_d = std::numeric_limits<int>::max();
        int best_k = 0, best_pos = 0;
        for (int k = 0; k < m; ++k) {
            const auto& sq = sc.seq[k];
            int len = static_cast<int>(sq.size());
            for (int pos = 0; pos <= len; ++pos) {
                int delta = ins_delta(inst, k, sq, pos, u);
                int cand_c = sc.load[k] + delta;
                if (cand_c < best_c || (cand_c == best_c && delta < best_d)) {
                    best_c = cand_c;
                    best_d = delta;
                    best_k = k;
                    best_pos = pos;
                }
            }
        }
        sc.seq[best_k].insert(sc.seq[best_k].begin() + best_pos, u);
        sc.load[best_k] += best_d;
    }
    recompute_metrics(sc);
}

// =========================================================================
// Machine-Assignment Path-Relinking (between cur and elite guide)
// =========================================================================
static bool path_relink(
    const Instance& inst, const Schedule& start_sc, const Schedule& guide_sc,
    Schedule& out_best, SolveStats& stats, std::mt19937_64& rng
) {
    const int n = inst.n;
    const int m = inst.m;
    std::vector<int> cur_mach(n, -1), guide_mach(n, -1);
    for (int k = 0; k < m; ++k) {
        for (int j : start_sc.seq[k]) cur_mach[j] = k;
        for (int j : guide_sc.seq[k]) guide_mach[j] = k;
    }
    std::vector<int> diff_jobs;
    for (int j = 0; j < n; ++j) {
        if (cur_mach[j] != guide_mach[j]) diff_jobs.push_back(j);
    }
    if (diff_jobs.size() < 2) return false;

    std::shuffle(diff_jobs.begin(), diff_jobs.end(), rng);
    Schedule cur = start_sc;
    Schedule best_mid = start_sc;
    int best_mid_cmax = std::numeric_limits<int>::max();
    bool has_mid = false;

    int max_steps = std::min(static_cast<int>(diff_jobs.size()) - 1, 24);
    for (int step = 0; step < max_steps; ++step) {
        int u = diff_jobs[step];
        int k_from = cur_mach[u];
        int k_to = guide_mach[u];
        if (k_from == k_to) continue;

        // Remove u from k_from
        auto& sf = cur.seq[k_from];
        int pf = -1;
        for (int i = 0; i < static_cast<int>(sf.size()); ++i) {
            if (sf[i] == u) {
                pf = i;
                break;
            }
        }
        if (pf < 0) continue;
        cur.load[k_from] += rem_delta(inst, k_from, sf, pf);
        sf.erase(sf.begin() + pf);

        // Insert u at best O(1) position on k_to
        auto& st = cur.seq[k_to];
        int best_d = std::numeric_limits<int>::max();
        int best_p = 0;
        for (int p = 0; p <= static_cast<int>(st.size()); ++p) {
            int d = ins_delta(inst, k_to, st, p, u);
            if (d < best_d) {
                best_d = d;
                best_p = p;
            }
        }
        st.insert(st.begin() + best_p, u);
        cur.load[k_to] += best_d;
        cur_mach[u] = k_to;
        recompute_metrics(cur);

        if (step >= 1 && cur.cmax < best_mid_cmax) {
            best_mid_cmax = cur.cmax;
            best_mid = cur;
            has_mid = true;
        }
    }

    if (!has_mid) return false;
    run_prism_vns(inst, best_mid, true, true, stats);
    if (best_mid.cmax < out_best.cmax ||
        (best_mid.cmax == out_best.cmax && best_mid.sum_sq < out_best.sum_sq)) {
        bool strictly_better = (best_mid.cmax < out_best.cmax);
        out_best = best_mid;
        if (strictly_better) ++stats.pr_improvements;
        return strictly_better;
    }
    return false;
}

// =========================================================================
// Main Solver Modes (4 Equal-Time 1T Ablation Arms + Deep 8T PRISM)
// =========================================================================
static Schedule solve_instance(
    const Instance& inst, const std::string& mode, double time_limit_sec,
    int num_threads, uint64_t seed, SolveStats& stats
) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    stats = SolveStats{};
    stats.blind_lb = compute_blind_lb(inst);

    std::mt19937_64 rng(seed);
    Schedule init_sc = construct_schedule(inst, 0, rng);
    stats.init_cmax = init_sc.cmax;

    if (mode == "construct_ect") {
        stats.best_cmax = init_sc.cmax;
        stats.elapsed_sec = elapsed();
        return init_sc;
    }

    if (mode == "ig_reloc_only") {
        // Equal-time 1T Ablation Arm 2: Basic Iterated Greedy + N1 Relocate ONLY
        // (No intra-ATSP polish, no N2 Swap, no N3 Block-2, no N5 Ejection, no sum_sq tie-break)
        Schedule best = init_sc;
        ls_n1_relocate(inst, best, false, stats);
        Schedule cur = best;
        int d_base = std::max(2, std::min(8, inst.n / 8));
        while (elapsed() < time_limit_sec && best.cmax > stats.blind_lb) {
            ++stats.iterations;
            Schedule cand = cur;
            ruin_and_recreate(inst, cand, d_base, false, rng);
            ls_n1_relocate(inst, cand, false, stats);
            if (cand.cmax <= cur.cmax) {
                cur = cand;
                if (cand.cmax < best.cmax) best = cand;
            } else if ((rng() % 100) < 10) {
                cur = cand;
            }
        }
        stats.best_cmax = best.cmax;
        stats.elapsed_sec = elapsed();
        return best;
    }

    if (mode == "ls_no_ig") {
        // Equal-time 1T Ablation Arm 3: Multi-Start PRISM-VNS (N1..N4) WITHOUT IG Ruin-Recreate & WITHOUT N5 Ejection
        Schedule best = init_sc;
        run_prism_vns(inst, best, false, true, stats);
        int variant = 1;
        while (elapsed() < time_limit_sec && best.cmax > stats.blind_lb) {
            ++stats.iterations;
            Schedule cand = construct_schedule(inst, variant, rng);
            variant = (variant < 3) ? (variant + 1) : 3;
            run_prism_vns(inst, cand, false, true, stats);
            if (cand.cmax < best.cmax || (cand.cmax == best.cmax && cand.sum_sq < best.sum_sq)) {
                best = cand;
            }
        }
        stats.best_cmax = best.cmax;
        stats.elapsed_sec = elapsed();
        return best;
    }

    if (mode == "prism_1t" || num_threads <= 1) {
        // Full BW-UPMSP-PRISM (1T): Multi-init + Full PRISM-VNS (N1..N4 + N5 Ejection + sum_sq) + Bottleneck IG
        Schedule best = init_sc;
        run_prism_vns(inst, best, true, true, stats);
        for (int v = 1; v <= 2 && elapsed() < time_limit_sec * 0.25; ++v) {
            Schedule cand = construct_schedule(inst, v, rng);
            run_prism_vns(inst, cand, true, true, stats);
            if (cand.cmax < best.cmax || (cand.cmax == best.cmax && cand.sum_sq < best.sum_sq)) {
                best = cand;
            }
        }
        Schedule cur = best;
        int stag = 0;
        int d_min = std::max(2, std::min(4, inst.n / 3));
        int d_max = std::max(d_min + 1, std::min(16, std::max(5, inst.n / 6)));
        int cur_d = d_min;

        while (elapsed() < time_limit_sec && best.cmax > stats.blind_lb) {
            ++stats.iterations;
            Schedule cand = cur;
            ruin_and_recreate(inst, cand, cur_d, true, rng);
            run_prism_vns(inst, cand, true, true, stats);

            if (cand.cmax < best.cmax || (cand.cmax == best.cmax && cand.sum_sq < best.sum_sq)) {
                bool strict = (cand.cmax < best.cmax);
                best = cand;
                cur = cand;
                if (strict) {
                    stag = 0;
                    cur_d = d_min;
                }
            } else {
                // Record-to-record + adaptive acceptance
                double tol = std::max(1.0, 0.015 * best.cmax);
                if (cand.cmax <= cur.cmax ||
                    (cand.cmax <= best.cmax + static_cast<int>(tol) && (rng() % 100) < 35)) {
                    cur = cand;
                }
                ++stag;
                if (stag >= 12) {
                    cur_d = std::min(d_max, cur_d + 2);
                    if (stag >= 30) {
                        // Strong shake from best
                        cur = best;
                        ruin_and_recreate(inst, cur, d_max, true, rng);
                        run_prism_vns(inst, cur, true, true, stats);
                        stag = 0;
                        cur_d = d_min;
                    }
                }
            }
        }
        stats.best_cmax = best.cmax;
        stats.elapsed_sec = elapsed();
        return best;
    }

    // =====================================================================
    // Deep Cooperative Multi-Island OpenMP BW-UPMSP-PRISM (prism_8t)
    // =====================================================================
    int T = std::max(1, num_threads);
#ifdef _OPENMP
    omp_set_num_threads(T);
#endif
    std::vector<Schedule> island_best(T);
    std::vector<SolveStats> island_stats(T);
    std::atomic<int> global_best_cmax(init_sc.cmax);
    std::atomic<bool> hit_lb(false);

    // Phase 1: Parallel Diverse Island Exploration (75% of budget)
    double phase1_end = time_limit_sec * 0.78;
    #pragma omp parallel num_threads(T)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::mt19937_64 trng(seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1));
        SolveStats& st = island_stats[tid];
        st.blind_lb = stats.blind_lb;

        int init_var = tid % 4;
        Schedule best = construct_schedule(inst, init_var, trng);
        run_prism_vns(inst, best, true, true, st);
        int cur_g = global_best_cmax.load(std::memory_order_relaxed);
        while (best.cmax < cur_g && !global_best_cmax.compare_exchange_weak(cur_g, best.cmax)) {}
        if (best.cmax <= st.blind_lb) hit_lb.store(true, std::memory_order_relaxed);

        Schedule cur = best;
        int d_min = std::max(2, std::min(3 + (tid % 3), inst.n / 3));
        int d_max = std::max(d_min + 2, std::min(18, std::max(6, inst.n / 5 + (tid % 4))));
        int cur_d = d_min;
        int stag = 0;

        while (elapsed() < phase1_end && !hit_lb.load(std::memory_order_relaxed)) {
            ++st.iterations;
            Schedule cand = cur;
            ruin_and_recreate(inst, cand, cur_d, (tid % 5 != 4), trng);
            run_prism_vns(inst, cand, true, true, st);

            if (cand.cmax < best.cmax || (cand.cmax == best.cmax && cand.sum_sq < best.sum_sq)) {
                bool strict = (cand.cmax < best.cmax);
                best = cand;
                cur = cand;
                if (strict) {
                    stag = 0;
                    cur_d = d_min;
                    int cg = global_best_cmax.load(std::memory_order_relaxed);
                    while (best.cmax < cg && !global_best_cmax.compare_exchange_weak(cg, best.cmax)) {}
                    if (best.cmax <= st.blind_lb) hit_lb.store(true, std::memory_order_relaxed);
                }
            } else {
                double tol = std::max(1.0, (0.012 + 0.004 * (tid % 4)) * best.cmax);
                if (cand.cmax <= cur.cmax ||
                    (cand.cmax <= best.cmax + static_cast<int>(tol) && (trng() % 100) < 35)) {
                    cur = cand;
                }
                ++stag;
                if (stag >= 10) {
                    cur_d = std::min(d_max, cur_d + 2);
                    if (stag >= 28) {
                        cur = best;
                        ruin_and_recreate(inst, cur, d_max, true, trng);
                        run_prism_vns(inst, cur, true, true, st);
                        stag = 0;
                        cur_d = d_min;
                    }
                }
            }
        }
        island_best[tid] = std::move(best);
    }

    // Build sorted elite pool across all T islands
    std::vector<int> elite_idx(T);
    std::iota(elite_idx.begin(), elite_idx.end(), 0);
    std::sort(elite_idx.begin(), elite_idx.end(), [&](int a, int b) {
        if (island_best[a].cmax != island_best[b].cmax)
            return island_best[a].cmax < island_best[b].cmax;
        return island_best[a].sum_sq < island_best[b].sum_sq;
    });
    Schedule elite_copy = island_best[elite_idx[0]];

    // Phase 2: Cooperative Machine-Assignment Path-Relinking + Final Intensification (remaining 22% budget)
    if (!hit_lb.load(std::memory_order_relaxed) && elapsed() < time_limit_sec) {
        std::vector<Schedule> pool;
        for (int idx : elite_idx) pool.push_back(island_best[idx]);

        #pragma omp parallel num_threads(T)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            std::mt19937_64 trng(seed + 0xbf58476d1ce4e5b9ULL * static_cast<uint64_t>(tid + 7));
            SolveStats& st = island_stats[tid];
            Schedule& best = island_best[tid];

            // Path-relink this island's best against top diverse elite(s)
            int max_pr = std::min(T, 3);
            for (int pr_r = 0; pr_r < max_pr && elapsed() < time_limit_sec && !hit_lb.load(std::memory_order_relaxed); ++pr_r) {
                int partner_id = (pr_r + tid) % max_pr;
                path_relink(inst, best, pool[partner_id], best, st, trng);
                if (best.cmax <= st.blind_lb) hit_lb.store(true, std::memory_order_relaxed);
            }

            // Final intensification from elite/path-relinked solution
            Schedule cur = (tid % 2 == 0) ? best : elite_copy;
            int d_base = std::max(2, std::min(6 + (tid % 4), inst.n / 4));
            while (elapsed() < time_limit_sec && !hit_lb.load(std::memory_order_relaxed)) {
                ++st.iterations;
                Schedule cand = cur;
                ruin_and_recreate(inst, cand, d_base, true, trng);
                run_prism_vns(inst, cand, true, true, st);
                if (cand.cmax < best.cmax || (cand.cmax == best.cmax && cand.sum_sq < best.sum_sq)) {
                    best = cand;
                    cur = cand;
                    if (best.cmax <= st.blind_lb) hit_lb.store(true, std::memory_order_relaxed);
                } else if (cand.cmax <= cur.cmax + 1 && (trng() % 100) < 30) {
                    cur = cand;
                }
            }
        }
    }

    // Aggregate best island & stats
    Schedule global_best = island_best[0];
    for (int t = 0; t < T; ++t) {
        stats.iterations += island_stats[t].iterations;
        stats.n1_moves += island_stats[t].n1_moves;
        stats.n2_moves += island_stats[t].n2_moves;
        stats.n3_moves += island_stats[t].n3_moves;
        stats.n4_moves += island_stats[t].n4_moves;
        stats.n5_ejection_moves += island_stats[t].n5_ejection_moves;
        stats.pr_improvements += island_stats[t].pr_improvements;
        if (island_best[t].cmax < global_best.cmax ||
            (island_best[t].cmax == global_best.cmax && island_best[t].sum_sq < global_best.sum_sq)) {
            global_best = island_best[t];
        }
    }
    stats.best_cmax = global_best.cmax;
    stats.elapsed_sec = elapsed();
    return global_best;
}

static bool write_certificate(const std::string& path, const Instance& inst, const Schedule& sc) {
    std::ofstream ofs(path);
    if (!ofs) return false;
    ofs << inst.n << " " << inst.m << " " << sc.cmax << "\n";
    for (int k = 0; k < inst.m; ++k) {
        ofs << k << " " << sc.seq[k].size();
        for (int j : sc.seq[k]) ofs << " " << j;
        ofs << "\n";
    }
    return ofs.good();
}

// =========================================================================
// Built-in Exhaustive Self-Test (10,000 O(1) Delta Checks + Exact Small-n Proof)
// =========================================================================
static int brute_force_opt(const Instance& inst) {
    const int n = inst.n;
    const int m = inst.m;
    int best = std::numeric_limits<int>::max();
    std::vector<std::vector<int>> seq(m);
    std::vector<int> load(m, 0);
    std::vector<uint8_t> used(n, 0);

    auto dfs = [&](auto&& self, int depth, int cur_max) -> void {
        if (cur_max >= best) return;
        if (depth == n) {
            best = cur_max;
            return;
        }
        // Try assigning next unused job to end of any machine
        for (int j = 0; j < n; ++j) {
            if (used[j]) continue;
            used[j] = 1;
            for (int k = 0; k < m; ++k) {
                int add = inst.P(k, j);
                if (!seq[k].empty()) add += inst.S(k, seq[k].back(), j);
                seq[k].push_back(j);
                load[k] += add;
                self(self, depth + 1, std::max(cur_max, load[k]));
                load[k] -= add;
                seq[k].pop_back();
            }
            used[j] = 0;
            // Only need to branch on first unused job? NO! Order on machine matters!
            // So we MUST try all unused jobs at this position OR assign jobs to machines then permute.
        }
    };
    // Better & faster exact DFS: assign each job 0..n-1 to a machine, then exact DP/perm per machine!
    (void)dfs;
    std::vector<int> assign(n, 0);
    auto eval_subset_opt = [&](int k, const std::vector<int>& jobs) -> int {
        int sz = static_cast<int>(jobs.size());
        if (sz == 0) return 0;
        if (sz == 1) return inst.P(k, jobs[0]);
        // Exact Held-Karp DP for asymmetric Hamiltonian path on machine k
        const int INF = 1e9;
        int full = 1 << sz;
        std::vector<int> dp(static_cast<size_t>(full) * sz, INF);
        for (int i = 0; i < sz; ++i) dp[(1 << i) * sz + i] = inst.P(k, jobs[i]);
        for (int mask = 1; mask < full; ++mask) {
            for (int last = 0; last < sz; ++last) {
                int cur = dp[mask * sz + last];
                if (cur >= INF) continue;
                for (int nxt = 0; nxt < sz; ++nxt) {
                    if (mask & (1 << nxt)) continue;
                    int nmask = mask | (1 << nxt);
                    int val = cur + inst.S(k, jobs[last], jobs[nxt]) + inst.P(k, jobs[nxt]);
                    if (val < dp[nmask * sz + nxt]) dp[nmask * sz + nxt] = val;
                }
            }
        }
        int ans = INF;
        for (int i = 0; i < sz; ++i) ans = std::min(ans, dp[(full - 1) * sz + i]);
        return ans;
    };

    auto enum_assign = [&](auto&& self, int j) -> void {
        if (j == n) {
            int cm = 0;
            for (int k = 0; k < m; ++k) {
                std::vector<int> jobs;
                for (int i = 0; i < n; ++i) if (assign[i] == k) jobs.push_back(i);
                int ck = eval_subset_opt(k, jobs);
                if (ck > cm) cm = ck;
                if (cm >= best) return;
            }
            best = cm;
            return;
        }
        for (int k = 0; k < m; ++k) {
            assign[j] = k;
            self(self, j + 1);
        }
    };
    enum_assign(enum_assign, 0);
    return best;
}

static int run_self_test() {
    std::mt19937_64 rng(20261227ULL);
    int64_t delta_checks = 0;
    int max_drift = 0;

    // 1. 10,000 exact O(1) incremental delta checks vs full scratch evaluation
    Instance inst;
    inst.n = 14;
    inst.m = 3;
    inst.p.resize(inst.m * inst.n);
    inst.s.resize(inst.m * inst.n * inst.n);
    for (int k = 0; k < inst.m; ++k) {
        for (int j = 0; j < inst.n; ++j) inst.p[k * inst.n + j] = 1 + static_cast<int>(rng() % 99);
        for (int i = 0; i < inst.n; ++i) {
            for (int j = 0; j < inst.n; ++j) {
                inst.s[(k * inst.n + i) * inst.n + j] = (i == j) ? 0 : static_cast<int>(1 + (rng() % 124));
            }
        }
    }

    for (int trial = 0; trial < 2500; ++trial) {
        Schedule sc = construct_schedule(inst, 3, rng);
        int k = static_cast<int>(rng() % inst.m);
        if (sc.seq[k].size() < 4) continue;
        int base_load = eval_machine_full(inst, k, sc.seq[k]);

        // Test rem_delta
        {
            auto seq2 = sc.seq[k];
            int pos = static_cast<int>(rng() % seq2.size());
            int d = rem_delta(inst, k, seq2, pos);
            seq2.erase(seq2.begin() + pos);
            int exact = eval_machine_full(inst, k, seq2) - base_load;
            max_drift = std::max(max_drift, std::abs(d - exact));
            ++delta_checks;
        }
        // Test ins_delta
        {
            auto seq2 = sc.seq[k];
            int pos = static_cast<int>(rng() % (seq2.size() + 1));
            int u = static_cast<int>(rng() % inst.n);
            int d = ins_delta(inst, k, seq2, pos, u);
            seq2.insert(seq2.begin() + pos, u);
            int exact = eval_machine_full(inst, k, seq2) - base_load;
            max_drift = std::max(max_drift, std::abs(d - exact));
            ++delta_checks;
        }
        // Test swap_same_delta
        {
            auto seq2 = sc.seq[k];
            int i = static_cast<int>(rng() % (seq2.size() - 1));
            int j = i + 1 + static_cast<int>(rng() % (seq2.size() - 1 - i));
            int d = swap_same_delta(inst, k, seq2, i, j);
            std::swap(seq2[i], seq2[j]);
            int exact = eval_machine_full(inst, k, seq2) - base_load;
            max_drift = std::max(max_drift, std::abs(d - exact));
            ++delta_checks;
        }
        // Test or_opt_intra_delta (b = 1, 2, 3)
        {
            auto seq2 = sc.seq[k];
            int len = static_cast<int>(seq2.size());
            int b = 1 + static_cast<int>(rng() % std::min(3, len - 1));
            int i = static_cast<int>(rng() % (len - b + 1));
            int dst = static_cast<int>(rng() % (len + 1));
            if (dst < i || dst > i + b) {
                int d = or_opt_intra_delta(inst, k, seq2, i, b, dst);
                apply_or_opt_intra(seq2, i, b, dst);
                int exact = eval_machine_full(inst, k, seq2) - base_load;
                max_drift = std::max(max_drift, std::abs(d - exact));
                ++delta_checks;
            }
        }
        // Test best_replace_reinsert_delta (N2*)
        {
            auto seq2 = sc.seq[k];
            int pos = static_cast<int>(rng() % seq2.size());
            int v = static_cast<int>(rng() % inst.n);
            auto [d, ins_pos] = best_replace_reinsert_delta(inst, k, seq2, pos, v);
            seq2.erase(seq2.begin() + pos);
            seq2.insert(seq2.begin() + ins_pos, v);
            int exact = eval_machine_full(inst, k, seq2) - base_load;
            max_drift = std::max(max_drift, std::abs(d - exact));
            ++delta_checks;
        }
        // Test block_rem_delta + block_ins_delta
        {
            auto seq2 = sc.seq[k];
            int p1 = static_cast<int>(rng() % (seq2.size() - 1));
            int u = seq2[p1], v = seq2[p1 + 1];
            int ic = inst.P(k, u) + inst.S(k, u, v) + inst.P(k, v);
            int dr = block_rem_delta(inst, k, seq2, p1, 2, ic);
            seq2.erase(seq2.begin() + p1, seq2.begin() + p1 + 2);
            int exact_r = eval_machine_full(inst, k, seq2) - base_load;
            max_drift = std::max(max_drift, std::abs(dr - exact_r));
            ++delta_checks;

            int mid_load = eval_machine_full(inst, k, seq2);
            int p2 = static_cast<int>(rng() % (seq2.size() + 1));
            int di = block_ins_delta(inst, k, seq2, p2, u, v, ic);
            seq2.insert(seq2.begin() + p2, v);
            seq2.insert(seq2.begin() + p2, u);
            int exact_i = eval_machine_full(inst, k, seq2) - mid_load;
            max_drift = std::max(max_drift, std::abs(di - exact_i));
            ++delta_checks;
        }
    }

    // 2. Exhaustive Held-Karp exact global OPT check on 16 random asymmetric UPMSP instances
    int exact_hits = 0;
    int lb_valid = 0;
    const int n_exact = 16;
    for (int t = 0; t < n_exact; ++t) {
        Instance sm;
        sm.n = (t % 2 == 0) ? 6 : 7;
        sm.m = (t % 2 == 0) ? 3 : 2;
        sm.p.resize(sm.m * sm.n);
        sm.s.resize(sm.m * sm.n * sm.n);
        for (int k = 0; k < sm.m; ++k) {
            for (int j = 0; j < sm.n; ++j) sm.p[k * sm.n + j] = 1 + static_cast<int>(rng() % 50);
            for (int i = 0; i < sm.n; ++i) {
                for (int j = 0; j < sm.n; ++j) {
                    sm.s[(k * sm.n + i) * sm.n + j] = (i == j) ? 0 : static_cast<int>(1 + (rng() % 60));
                }
            }
        }
        int opt = brute_force_opt(sm);
        int lb = compute_blind_lb(sm);
        if (lb <= opt) ++lb_valid;
        SolveStats st;
        Schedule sc = solve_instance(sm, "prism_1t", 0.04, 1, 100 + t, st);
        int verify_cmax = 0;
        for (int k = 0; k < sm.m; ++k) verify_cmax = std::max(verify_cmax, eval_machine_full(sm, k, sc.seq[k]));
        max_drift = std::max(max_drift, std::abs(verify_cmax - sc.cmax));
        if (sc.cmax == opt) ++exact_hits;
    }

    std::cout << "SELF_TEST: delta_checks=" << delta_checks
              << " max_drift=" << max_drift
              << " lb_valid=" << lb_valid << "/" << n_exact
              << " exact_opt_hits=" << exact_hits << "/" << n_exact << "\n";
    return (max_drift == 0 && lb_valid == n_exact && exact_hits == n_exact) ? 0 : 1;
}

} // namespace bw_upmsp

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return bw_upmsp::run_self_test();
    }
    if (argc < 2) {
        std::cerr << "Usage: bw_upmsp_prism <blind.upmsp> [--mode prism_1t] [--time 0.30] [--threads 1] [--seed 42] [--out cert.upmsp.sol]\n";
        return 2;
    }

    std::string input_path = argv[1];
    std::string mode = "prism_1t";
    double time_limit = 0.25;
    int threads = 1;
    uint64_t seed = 42;
    std::string out_path;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--time" && i + 1 < argc) time_limit = std::atof(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    bw_upmsp::Instance inst;
    if (!bw_upmsp::load_blind_upmsp(input_path, inst)) {
        std::cerr << "Failed to load blind UPMSP instance: " << input_path << "\n";
        return 1;
    }

    bw_upmsp::SolveStats stats;
    bw_upmsp::Schedule sc = bw_upmsp::solve_instance(inst, mode, time_limit, threads, seed, stats);

    // Final internal scratch consistency check before emitting
    int check_max = 0;
    for (int k = 0; k < inst.m; ++k) {
        int lk = bw_upmsp::eval_machine_full(inst, k, sc.seq[k]);
        if (lk != sc.load[k]) {
            std::cerr << "FATAL: internal load drift on machine " << k << "\n";
            return 3;
        }
        if (lk > check_max) check_max = lk;
    }
    if (check_max != sc.cmax) {
        std::cerr << "FATAL: internal cmax drift\n";
        return 3;
    }

    if (!out_path.empty()) {
        if (!bw_upmsp::write_certificate(out_path, inst, sc)) {
            std::cerr << "Failed to write certificate: " << out_path << "\n";
            return 1;
        }
    }

    std::cout << "{"
              << "\"mode\":\"" << mode << "\","
              << "\"n\":" << inst.n << ","
              << "\"m\":" << inst.m << ","
              << "\"threads\":" << threads << ","
              << "\"blind_lb\":" << stats.blind_lb << ","
              << "\"init_cmax\":" << stats.init_cmax << ","
              << "\"best_cmax\":" << stats.best_cmax << ","
              << "\"iterations\":" << stats.iterations << ","
              << "\"n1_moves\":" << stats.n1_moves << ","
              << "\"n2_moves\":" << stats.n2_moves << ","
              << "\"n3_moves\":" << stats.n3_moves << ","
              << "\"n4_moves\":" << stats.n4_moves << ","
              << "\"n5_ejection_moves\":" << stats.n5_ejection_moves << ","
              << "\"pr_improvements\":" << stats.pr_improvements << ","
              << "\"elapsed_sec\":" << stats.elapsed_sec
              << "}\n";
    return 0;
}
