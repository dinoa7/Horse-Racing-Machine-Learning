#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "csv_io.hpp"

// Runs N Monte Carlo trials for one race.
// Each trial samples a Gaussian perturbation with std dev `sigma` around each
// horse's predicted_finish_time. The horse with the lowest sampled time wins
// that trial. Returns win probabilities in the same order as `horses`.
//
// `sigma` is global for now; the function signature accepts it per-call so
// callers can pass a per-distance or per-class value without code changes.
std::vector<double> simulate_race(
    const std::vector<HorseEntry>& horses,
    double sigma,
    int n_trials,
    std::mt19937_64& rng
);

// One race: its id and its runners.
using Race = std::pair<std::string, std::vector<HorseEntry>>;

// Simulates every race, spreading races across `n_threads` worker threads.
// Each race gets its own RNG seeded from (seed, race index), so the output is
// identical for any thread count, including 1. n_threads <= 0 means "use all
// hardware threads". Returns one probability vector per race, in input order.
std::vector<std::vector<double>> simulate_all(
    const std::vector<Race>& races,
    double sigma,
    int n_trials,
    uint64_t seed,
    int n_threads
);

// ---------------------------------------------------------------------------
// Finishing-order simulation (for exotic bets)
// ---------------------------------------------------------------------------
// Trial counts for one race. Index i, j, k are positions in the race's runner
// list. `tierce` is skipped (left empty) for fields larger than MAX_TIERCE_FIELD.
struct RaceSim {
    static constexpr int MAX_TIERCE_FIELD = 24;
    int n = 0;
    int trials = 0;
    std::vector<uint32_t> first;   // [i]        i wins
    std::vector<uint32_t> top2;    // [i]        i finishes 1st or 2nd
    std::vector<uint32_t> top3;    // [i]        i finishes 1st, 2nd or 3rd
    std::vector<uint32_t> exacta;  // [i*n+j]    i 1st, j 2nd
    std::vector<uint32_t> tierce;  // [(i*n+j)*n+k]  i 1st, j 2nd, k 3rd

    double p_win(int i) const { return static_cast<double>(first[i]) / trials; }
    double p_top2(int i) const { return static_cast<double>(top2[i]) / trials; }
    double p_top3(int i) const { return static_cast<double>(top3[i]) / trials; }
    double p_exacta(int i, int j) const;        // i then j, in order
    double p_quinella(int i, int j) const;      // i and j first two, any order
    double p_tierce(int i, int j, int k) const; // i, j, k in order
    double p_trio(int i, int j, int k) const;   // i, j, k first three, any order
};

// Same sampling as simulate_race (same RNG draws in the same order, so the
// winner of every trial is identical), but records the first three finishers.
RaceSim simulate_race_order(
    const std::vector<HorseEntry>& horses,
    double sigma,
    int n_trials,
    std::mt19937_64& rng
);

// Threaded version over all races; same seeding scheme as simulate_all, so
// first[i] / trials equals simulate_all's win probability exactly.
std::vector<RaceSim> simulate_all_order(
    const std::vector<Race>& races,
    double sigma,
    int n_trials,
    uint64_t seed,
    int n_threads
);
