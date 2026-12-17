#pragma once
// Duplicate-deal evaluation (docs/DESIGN.md: evaluation at every step). Each
// deal is played twice with the same cards, the teams swapping agents, so the
// comparison is how two agents handled the same cards; the paired differences
// give the mean and its 95% interval.

#include "cardbot/game.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace cardbot {

struct DuelResult {
    int pairs = 0;
    double mean = 0;      // A's paired metric per deal (for duel(): average payoff over both tables)
    double ci95 = 0;      // half-width of the 95% interval of the mean
    double a_better = 0;  // share of pairs where A did better than B on the same cards
    double a_tied = 0;    // share of pairs where A and B tied on the same cards
};

/**
 * A against B on `pairs` deals with a custom paired metric combine(a_table0, a_table1)
 * (for example, WBF IMPs from the difference of the two tables' duplicate scores).
 * deal(seed) makes a fresh game; the team of seat 0 plays A at table 0 and B at table 1.
 * Deals run on `threads` threads, reproducible for a given seed.
 */
template <class G, class Combine>
DuelResult duelPaired(const std::function<G(std::uint64_t)>& deal, const Agent<G>& a, const Agent<G>& b, int pairs,
                      Combine&& combine, std::uint64_t seed = 1, unsigned threads = 1) {
    std::vector<double> diff(std::size_t(pairs), 0.0);
    std::atomic<int> next{0};
    auto work = [&]() {
        for (int i; (i = next++) < pairs;) {
            const std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + std::uint64_t(i);
            double res[2]{0.0, 0.0};
            for (int table = 0; table < 2; ++table) {
                G g = deal(s);
                const int a_team = table == 0 ? g.team(0) : 1 - g.team(0);
                std::vector<Agent<G>> agents;
                int a_seat = -1;
                for (int seat = 0; seat < G::kPlayers; ++seat) {
                    const bool is_a = g.team(seat) == a_team;
                    agents.push_back(is_a ? a : b);
                    if (is_a && a_seat < 0) a_seat = seat;
                }
                std::mt19937_64 rng(s ^ (0xD1B54A32D192ED03ull * std::uint64_t(table + 1)));
                const G end = playOut(std::move(g), agents, rng);
                res[table] = end.payoff(a_seat);
            }
            diff[std::size_t(i)] = combine(res[0], res[1]);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();

    DuelResult r;
    r.pairs = pairs;
    if (pairs == 0) return r;
    double s1 = 0, s2 = 0;
    int better = 0, tied = 0;
    for (double d : diff) {
        s1 += d;
        s2 += d * d;
        if (d > 0) ++better;
        else if (d == 0) ++tied;
    }
    r.mean = s1 / pairs;
    const double var = pairs > 1 ? (s2 - s1 * s1 / pairs) / (pairs - 1) : 0;
    r.ci95 = 1.96 * std::sqrt(std::max(var, 0.0) / pairs);
    r.a_better = double(better) / pairs;
    r.a_tied = double(tied) / pairs;
    return r;
}

/**
 * A against B on `pairs` deals. deal(seed) makes a fresh game; the team of
 * seat 0 plays A at the first table and B at the second. The payoff counted is
 * that of a seat of A's team. Deals run on `threads` threads, each deal with
 * its own seeded generator, so a run is reproducible for a given seed.
 */
template <class G>
DuelResult duel(const std::function<G(std::uint64_t)>& deal, const Agent<G>& a, const Agent<G>& b, int pairs,
                std::uint64_t seed = 1, unsigned threads = 1) {
    return duelPaired<G>(deal, a, b, pairs, [](double t0, double t1) { return (t0 + t1) / 2.0; }, seed, threads);
}

namespace detail {
inline DuelResult summarizeDuel(const std::vector<double>& diff) {
    DuelResult r;
    const int n = int(diff.size());
    r.pairs = n;
    if (n == 0) return r;
    double s1 = 0, s2 = 0;
    int better = 0, tied = 0;
    for (double d : diff) {
        s1 += d;
        s2 += d * d;
        if (d > 0) ++better;
        else if (d == 0) ++tied;
    }
    r.mean = s1 / n;
    const double var = n > 1 ? (s2 - s1 * s1 / n) / (n - 1) : 0;
    r.ci95 = 1.96 * std::sqrt(std::max(var, 0.0) / n);
    r.a_better = double(better) / n;
    r.a_tied = double(tied) / n;
    return r;
}
}  // namespace detail

/**
 * N-table cyclic duplicate for individual / dynamic-partnership games (e.g.
 * Kleurenwiezen, Skat, Hearts): each deal is played G::kPlayers times, with
 * agent `a` rotating through seats 0..kPlayers-1 while `b` occupies all other
 * seats. Averaging `a`'s payoff across all seats cancels deal luck completely
 * (zero identically when a == b on zero-sum games) and tests mixed-partner play.
 */
template <class G>
DuelResult duelSeats(const std::function<G(std::uint64_t)>& deal, const Agent<G>& a, const Agent<G>& b, int deals,
                     std::uint64_t seed = 1, unsigned threads = 1) {
    std::vector<double> diff(std::size_t(deals), 0.0);
    std::atomic<int> next{0};
    auto work = [&]() {
        for (int i; (i = next++) < deals;) {
            const std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + std::uint64_t(i);
            double sum = 0.0;
            for (int a_seat = 0; a_seat < G::kPlayers; ++a_seat) {
                G g = deal(s);
                std::vector<Agent<G>> agents(std::size_t(G::kPlayers), b);
                agents[std::size_t(a_seat)] = a;
                std::mt19937_64 rng(s ^ (0xD1B54A32D192ED03ull * std::uint64_t(a_seat + 1)));
                const G end = playOut(std::move(g), agents, rng);
                sum += end.payoff(a_seat);
            }
            diff[std::size_t(i)] = sum / double(G::kPlayers);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    return detail::summarizeDuel(diff);
}

/**
 * 6-table balanced 2A-vs-2B duplicate for 4-player dynamic-partnership games:
 * plays all C(4, 2) = 6 assignments of two A seats and two B seats on the same
 * deal, averaging A's per-seat payoff across all 6 tables. Captures both A+A
 * partnership synergy and A+B mixed-partner play with zero deal-luck bias.
 */
template <class G>
DuelResult duelBalanced2v2(const std::function<G(std::uint64_t)>& deal, const Agent<G>& a, const Agent<G>& b,
                           int deals, std::uint64_t seed = 1, unsigned threads = 1) {
    static_assert(G::kPlayers == 4, "duelBalanced2v2 requires a 4-player game");
    static constexpr int kPairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    std::vector<double> diff(std::size_t(deals), 0.0);
    std::atomic<int> next{0};
    auto work = [&]() {
        for (int i; (i = next++) < deals;) {
            const std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + std::uint64_t(i);
            double sum = 0.0;
            for (int t = 0; t < 6; ++t) {
                G g = deal(s);
                std::vector<Agent<G>> agents(4, b);
                const int s0 = kPairs[t][0], s1 = kPairs[t][1];
                agents[std::size_t(s0)] = a;
                agents[std::size_t(s1)] = a;
                std::mt19937_64 rng(s ^ (0x94D049BB133111EBull * std::uint64_t(t + 1)));
                const G end = playOut(std::move(g), agents, rng);
                sum += 0.5 * (end.payoff(s0) + end.payoff(s1));
            }
            diff[std::size_t(i)] = sum / 6.0;
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    return detail::summarizeDuel(diff);
}

}  // namespace cardbot
