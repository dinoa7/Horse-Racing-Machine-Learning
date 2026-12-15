#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdio>
#include <fstream>
#include <random>

#include "csv_io.hpp"
#include "metrics.hpp"
#include "simulation.hpp"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static HorseEntry make_entry(const std::string& race, const std::string& horse,
                              double pred, double actual, int won, double odds) {
    return {race, horse, pred, actual, won, odds};
}

static SimResult make_result(const std::string& race, const std::string& horse,
                              double prob, int won, double odds) {
    return {race, horse, prob, won, odds};
}

// ---------------------------------------------------------------------------
// simulation tests
// ---------------------------------------------------------------------------
TEST_CASE("Single horse in a race always wins", "[simulation]") {
    std::mt19937_64 rng(0);
    auto probs = simulate_race({make_entry("r1", "h1", 80.0, 80.5, 1, 1.5)},
                               0.5, 1000, rng);
    REQUIRE(probs.size() == 1);
    REQUIRE(probs[0] == Catch::Approx(1.0));
}

TEST_CASE("Clearly faster horse wins nearly every trial", "[simulation]") {
    // 30 second gap with sigma = 0.5 => faster horse wins ~100% of trials
    std::mt19937_64 rng(1);
    std::vector<HorseEntry> field = {
        make_entry("r1", "fast", 60.0, 60.1, 1, 2.0),
        make_entry("r1", "slow", 90.0, 90.5, 0, 5.0),
    };
    auto probs = simulate_race(field, 0.5, 10'000, rng);
    REQUIRE(probs[0] > 0.999);
    REQUIRE(probs[1] < 0.001);
}

TEST_CASE("Two identical horses split win probability near 50/50", "[simulation]") {
    std::mt19937_64 rng(2);
    std::vector<HorseEntry> field = {
        make_entry("r1", "h1", 80.0, 80.0, 1, 2.0),
        make_entry("r1", "h2", 80.0, 80.5, 0, 2.0),
    };
    auto probs = simulate_race(field, 1.0, 100'000, rng);
    REQUIRE(probs[0] == Catch::Approx(0.5).epsilon(0.02));
    REQUIRE(probs[1] == Catch::Approx(0.5).epsilon(0.02));
}

TEST_CASE("Win probabilities for a full field sum to exactly 1.0", "[simulation]") {
    std::mt19937_64 rng(3);
    std::vector<HorseEntry> field;
    for (int i = 0; i < 12; ++i) {
        field.push_back(make_entry("r1", "h" + std::to_string(i),
                                   80.0 + i * 0.3, 80.0 + i * 0.3,
                                   i == 0 ? 1 : 0, 2.0 + i));
    }
    auto probs = simulate_race(field, 0.5, 10'000, rng);
    double total = 0.0;
    for (double p : probs) total += p;
    // Exact by construction: win_counts sum to n_trials.
    REQUIRE(total == Catch::Approx(1.0).epsilon(1e-9));
}

// ---------------------------------------------------------------------------
// metrics tests
// ---------------------------------------------------------------------------
TEST_CASE("Top-1 accuracy is 1.0 when model assigns highest prob to actual winner",
          "[metrics]") {
    std::vector<SimResult> results = {
        make_result("r1", "winner", 0.85, 1, 2.0),
        make_result("r1", "loser1", 0.10, 0, 5.0),
        make_result("r1", "loser2", 0.05, 0, 9.0),
    };
    auto m = compute_metrics(results);
    REQUIRE(m.top1_accuracy == Catch::Approx(1.0));
    REQUIRE(m.n_races == 1);
    REQUIRE(m.n_horses == 3);
}

TEST_CASE("Top-1 accuracy is 0.0 when model consistently picks the wrong horse",
          "[metrics]") {
    std::vector<SimResult> results = {
        make_result("r1", "winner", 0.10, 1, 2.0),
        make_result("r1", "loser",  0.90, 0, 1.2),
    };
    auto m = compute_metrics(results);
    REQUIRE(m.top1_accuracy == Catch::Approx(0.0));
}

TEST_CASE("Brier score is 0 for perfect probability assignments", "[metrics]") {
    std::vector<SimResult> results = {
        make_result("r1", "winner", 1.0, 1, 2.0),
        make_result("r1", "loser",  0.0, 0, 5.0),
    };
    auto m = compute_metrics(results);
    REQUIRE(m.brier_score == Catch::Approx(0.0).margin(1e-9));
}

// ---------------------------------------------------------------------------
// threaded simulation tests
// ---------------------------------------------------------------------------
static std::vector<Race> make_races(int n_races, int field) {
    std::vector<Race> races;
    for (int r = 0; r < n_races; ++r) {
        std::vector<HorseEntry> horses;
        for (int h = 0; h < field; ++h) {
            horses.push_back(make_entry("r" + std::to_string(r), "h" + std::to_string(h),
                                        80.0 + 0.2 * h + 0.01 * r, 80.0, h == 0 ? 1 : 0, 2.0 + h));
        }
        races.emplace_back("r" + std::to_string(r), horses);
    }
    return races;
}

TEST_CASE("Threaded results do not depend on thread count", "[threads]") {
    auto races = make_races(37, 12);
    auto one   = simulate_all(races, 0.8, 2'000, 42, 1);
    auto four  = simulate_all(races, 0.8, 2'000, 42, 4);
    auto many  = simulate_all(races, 0.8, 2'000, 42, 64);
    REQUIRE(one.size() == races.size());
    REQUIRE(one == four);
    REQUIRE(one == many);
}

TEST_CASE("Every race's probabilities sum to 1 under threading", "[threads]") {
    auto races = make_races(20, 9);
    auto out = simulate_all(races, 0.5, 5'000, 7, 0);
    for (const auto& probs : out) {
        double total = 0.0;
        for (double p : probs) total += p;
        REQUIRE(total == Catch::Approx(1.0).epsilon(1e-9));
    }
}

TEST_CASE("Different seeds give different draws", "[threads]") {
    auto races = make_races(5, 6);
    REQUIRE(simulate_all(races, 0.8, 1'000, 1, 2) != simulate_all(races, 0.8, 1'000, 2, 2));
}

TEST_CASE("Empty input returns empty output", "[threads]") {
    REQUIRE(simulate_all({}, 0.8, 100, 1, 4).empty());
}

TEST_CASE("CSV reader ignores extra trailing columns", "[csv]") {
    const std::string path = "test_extra_cols.csv";
    {
        std::ofstream f(path);
        f << "race_id,horse_id,predicted_finish_time,actual_finish_time,won,win_odds,date\n";
        f << "5722,1055,111.2,111.43,0.0,9.9,2004-11-03\n";
        f << "5722,3552,111.0,111.18,1.0,2.7,2004-11-03\n";
    }
    auto rows = read_sim_input(path);
    REQUIRE(rows.size() == 2);
    REQUIRE(rows[1].won == 1);
    REQUIRE(rows[0].win_odds == Catch::Approx(9.9));
    std::remove(path.c_str());
}
