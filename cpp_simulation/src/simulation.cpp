#include "simulation.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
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

// Runs fn(race_index, rng) for every race on a pool of workers. Workers pull
// the next index from a shared counter; each race has its own RNG seeded from
// (seed, index), so results do not depend on the number of threads.
template <typename Fn>
static void for_each_race(size_t n_races, uint64_t seed, int n_threads, Fn fn) {
    if (n_races == 0) return;
    unsigned hw = std::thread::hardware_concurrency();
    int workers = n_threads > 0 ? n_threads : static_cast<int>(hw > 0 ? hw : 1);
    workers = std::max(1, std::min<int>(workers, static_cast<int>(n_races)));

    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i = next.fetch_add(1); i < n_races; i = next.fetch_add(1)) {
            std::seed_seq seq{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                              static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32)};
            std::mt19937_64 rng(seq);
            fn(i, rng);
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
}

std::vector<std::vector<double>> simulate_all(
    const std::vector<Race>& races,
    double sigma,
    int n_trials,
    uint64_t seed,
    int n_threads
) {
    // Each slot of `out` is written by exactly one thread, so no locking is needed.
    std::vector<std::vector<double>> out(races.size());
    for_each_race(races.size(), seed, n_threads, [&](size_t i, std::mt19937_64& rng) {
        out[i] = simulate_race(races[i].second, sigma, n_trials, rng);
    });
    return out;
}

RaceSim simulate_race_order(
    const std::vector<HorseEntry>& horses,
    double sigma,
    int n_trials,
    std::mt19937_64& rng
) {
    const int n = static_cast<int>(horses.size());
    RaceSim sim;
    sim.n = n;
    sim.trials = n_trials;
    sim.first.assign(n, 0);
    sim.top2.assign(n, 0);
    sim.top3.assign(n, 0);
    sim.exacta.assign(static_cast<size_t>(n) * n, 0);
    const bool keep_tierce = n >= 3 && n <= RaceSim::MAX_TIERCE_FIELD;
    if (keep_tierce) sim.tierce.assign(static_cast<size_t>(n) * n * n, 0);

    std::normal_distribution<double> noise(0.0, sigma);
    const double inf = std::numeric_limits<double>::infinity();

    for (int trial = 0; trial < n_trials; ++trial) {
        // Track the three fastest sampled times. Strict < keeps the earlier
        // runner on an exact tie, matching simulate_race.
        double t1 = inf, t2 = inf, t3 = inf;
        int i1 = -1, i2 = -1, i3 = -1;
        for (int i = 0; i < n; ++i) {
            double t = horses[i].predicted_finish_time + noise(rng);
            if (t < t1)      { t3 = t2; i3 = i2; t2 = t1; i2 = i1; t1 = t; i1 = i; }
            else if (t < t2) { t3 = t2; i3 = i2; t2 = t;  i2 = i; }
            else if (t < t3) { t3 = t;  i3 = i; }
        }
        ++sim.first[i1]; ++sim.top2[i1]; ++sim.top3[i1];
        if (i2 >= 0) {
            ++sim.top2[i2]; ++sim.top3[i2];
            ++sim.exacta[static_cast<size_t>(i1) * n + i2];
        }
        if (i3 >= 0) {
            ++sim.top3[i3];
            if (keep_tierce) ++sim.tierce[(static_cast<size_t>(i1) * n + i2) * n + i3];
        }
    }
    return sim;
}

double RaceSim::p_exacta(int i, int j) const {
    return static_cast<double>(exacta[static_cast<size_t>(i) * n + j]) / trials;
}

double RaceSim::p_quinella(int i, int j) const {
    return p_exacta(i, j) + p_exacta(j, i);
}

double RaceSim::p_tierce(int i, int j, int k) const {
    if (tierce.empty()) return 0.0;
    return static_cast<double>(tierce[(static_cast<size_t>(i) * n + j) * n + k]) / trials;
}

double RaceSim::p_trio(int i, int j, int k) const {
    return p_tierce(i, j, k) + p_tierce(i, k, j) + p_tierce(j, i, k) +
           p_tierce(j, k, i) + p_tierce(k, i, j) + p_tierce(k, j, i);
}

std::vector<RaceSim> simulate_all_order(
    const std::vector<Race>& races,
    double sigma,
    int n_trials,
    uint64_t seed,
    int n_threads
) {
    std::vector<RaceSim> out(races.size());
    for_each_race(races.size(), seed, n_threads, [&](size_t i, std::mt19937_64& rng) {
        out[i] = simulate_race_order(races[i].second, sigma, n_trials, rng);
    });
    return out;
}
