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
