#include "simulation.hpp"
#include <algorithm>
#include <atomic>
#include <thread>

std::vector<double> simulate_race(
    const std::vector<HorseEntry>& horses,
    double sigma,
    int n_trials,
    std::mt19937_64& rng
) {
    const int n = static_cast<int>(horses.size());
    std::vector<int> win_counts(n, 0);
    std::normal_distribution<double> noise(0.0, sigma);

    for (int trial = 0; trial < n_trials; ++trial) {
        int winner = 0;
        double best = horses[0].predicted_finish_time + noise(rng);
        for (int i = 1; i < n; ++i) {
            double t = horses[i].predicted_finish_time + noise(rng);
            if (t < best) {
                best = t;
                winner = i;
            }
        }
        ++win_counts[winner];
    }

    std::vector<double> probs(n);
    for (int i = 0; i < n; ++i) {
        probs[i] = static_cast<double>(win_counts[i]) / n_trials;
    }
    return probs;
}

std::vector<std::vector<double>> simulate_all(
    const std::vector<Race>& races,
    double sigma,
    int n_trials,
    uint64_t seed,
    int n_threads
) {
    std::vector<std::vector<double>> out(races.size());
    if (races.empty()) return out;

    unsigned hw = std::thread::hardware_concurrency();
    int workers = n_threads > 0 ? n_threads : static_cast<int>(hw > 0 ? hw : 1);
    workers = std::max(1, std::min<int>(workers, static_cast<int>(races.size())));

    // Workers pull the next race index from a shared counter (simple dynamic
    // load balancing; field sizes differ). Each slot of `out` is written by
    // exactly one thread, so no locking is needed.
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i = next.fetch_add(1); i < races.size(); i = next.fetch_add(1)) {
            std::seed_seq seq{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                              static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32)};
            std::mt19937_64 rng(seq);
            out[i] = simulate_race(races[i].second, sigma, n_trials, rng);
        }
    };

    if (workers == 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (int t = 0; t < workers; ++t) pool.emplace_back(work);
        for (auto& th : pool) th.join();
    }
    return out;
}
