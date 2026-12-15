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

// ---------------------------------------------------------------------------
// finishing-order simulation and exotic bets
// ---------------------------------------------------------------------------
#include "exotics.hpp"

static std::vector<HorseEntry> ranked_field(int n, double gap) {
    // Runner i is predicted `gap` seconds slower than runner i-1 and actually finished i+1-th.
    std::vector<HorseEntry> f;
    for (int i = 0; i < n; ++i) {
        HorseEntry e = make_entry("r1", "h" + std::to_string(i), 80.0 + gap * i, 80.0 + i, i == 0, 3.0 + i);
        e.result = i + 1;
        f.push_back(e);
    }
    return f;
}

TEST_CASE("Order simulation gives the same win probabilities as simulate_race", "[exotics]") {
    auto field = ranked_field(10, 0.2);
    std::mt19937_64 a(11), b(11);
    auto win = simulate_race(field, 0.7, 20'000, a);
    auto sim = simulate_race_order(field, 0.7, 20'000, b);
    for (int i = 0; i < 10; ++i) REQUIRE(sim.p_win(i) == win[i]);
}

TEST_CASE("Exotic probabilities are consistent with each other", "[exotics]") {
    auto field = ranked_field(8, 0.25);
    std::mt19937_64 rng(5);
    auto s = simulate_race_order(field, 0.8, 50'000, rng);
    const int n = s.n;
    double win = 0, top2 = 0, top3 = 0, exacta = 0, quinella = 0, tierce = 0, trio = 0;
    for (int i = 0; i < n; ++i) {
        win += s.p_win(i); top2 += s.p_top2(i); top3 += s.p_top3(i);
        double first_i = 0;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            exacta += s.p_exacta(i, j);
            first_i += s.p_exacta(i, j);
            if (i < j) quinella += s.p_quinella(i, j);
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                tierce += s.p_tierce(i, j, k);
                if (i < j && j < k) trio += s.p_trio(i, j, k);
            }
        }
        REQUIRE(first_i == Catch::Approx(s.p_win(i)).margin(1e-12));  // exactas with i first = P(i wins)
    }
    REQUIRE(win == Catch::Approx(1.0));
    REQUIRE(top2 == Catch::Approx(2.0));
    REQUIRE(top3 == Catch::Approx(3.0));
    REQUIRE(exacta == Catch::Approx(1.0));
    REQUIRE(quinella == Catch::Approx(1.0));
    REQUIRE(tierce == Catch::Approx(1.0));
    REQUIRE(trio == Catch::Approx(1.0));
    // A better runner is more likely to win, to run top 2 and to run top 3.
    REQUIRE(s.p_win(0) > s.p_win(3));
    REQUIRE(s.p_top3(0) > s.p_top3(3));
    REQUIRE(s.p_top3(0) >= s.p_top2(0));
    REQUIRE(s.p_top2(0) >= s.p_win(0));
}

TEST_CASE("Two-runner race: exacta equals win probability, no tierce", "[exotics]") {
    auto field = ranked_field(2, 0.5);
    std::mt19937_64 rng(9);
    auto s = simulate_race_order(field, 0.5, 10'000, rng);
    REQUIRE(s.p_exacta(0, 1) == s.p_win(0));
    REQUIRE(s.p_quinella(0, 1) == Catch::Approx(1.0));
    REQUIRE(s.tierce.empty());
    REQUIRE(s.p_trio(0, 1, 1) == 0.0);
}

TEST_CASE("Top exotics are sorted and flag the actual result", "[exotics]") {
    // Huge gaps: the simulated order is always h0, h1, h2, which is also the actual result.
    auto field = ranked_field(5, 30.0);
    std::mt19937_64 rng(1);
    auto s = simulate_race_order(field, 0.5, 2'000, rng);
    auto rows = top_exotics("r1", field, s, 3);
    REQUIRE(rows.size() == 12);  // 4 bet types x top 3
    REQUIRE(rows[0].bet_type == "quinella");
    REQUIRE(rows[0].combination == "h0-h1");
    REQUIRE(rows[0].probability == Catch::Approx(1.0));
    REQUIRE(rows[0].hit == 1);
    REQUIRE(rows[1].hit == 0);
    REQUIRE(rows[3].bet_type == "exacta");
    REQUIRE(rows[3].combination == "h0-h1");
    REQUIRE(rows[9].bet_type == "tierce");
    REQUIRE(rows[9].combination == "h0-h1-h2");
    REQUIRE(rows[9].hit == 1);
    for (size_t i = 1; i < 3; ++i) REQUIRE(rows[i].probability <= rows[i - 1].probability);

    auto summary = summarize_exotics({{"r1", field}}, {s});
    REQUIRE(summary.size() == 4);
    for (const auto& e : summary) {
        REQUIRE(e.races == 1);
        REQUIRE(e.top1_hit_rate == Catch::Approx(1.0));
        REQUIRE(e.mean_prob_actual == Catch::Approx(1.0));
    }
    REQUIRE(summary[0].uniform_prob == Catch::Approx(1.0 / 10));  // C(5,2) quinellas
    REQUIRE(summary[3].uniform_prob == Catch::Approx(1.0 / 60));  // 5*4*3 tierces
}

TEST_CASE("Exotics are not scored without finishing positions or with a dead heat", "[exotics]") {
    auto field = ranked_field(4, 0.3);
    std::mt19937_64 rng(1);
    auto s = simulate_race_order(field, 0.5, 1'000, rng);
    auto no_result = field;
    for (auto& h : no_result) h.result = 0;
    REQUIRE(top_exotics("r1", no_result, s, 1)[0].hit == -1);
    REQUIRE(summarize_exotics({{"r1", no_result}}, {s})[0].races == 0);
    auto dead_heat = field;
    dead_heat[1].result = 1;  // two winners
    REQUIRE(summarize_exotics({{"r1", dead_heat}}, {s})[1].races == 0);
}

TEST_CASE("Threaded order simulation matches threaded win simulation", "[exotics][threads]") {
    auto races = make_races(15, 11);
    auto win = simulate_all(races, 0.8, 3'000, 42, 3);
    auto ord1 = simulate_all_order(races, 0.8, 3'000, 42, 1);
    auto ord4 = simulate_all_order(races, 0.8, 3'000, 42, 4);
    for (size_t r = 0; r < races.size(); ++r) {
        REQUIRE(ord1[r].tierce == ord4[r].tierce);
        for (int i = 0; i < ord1[r].n; ++i) REQUIRE(ord1[r].p_win(i) == win[r][i]);
    }
}

TEST_CASE("CSV reader picks up the optional result column", "[csv]") {
    const std::string path = "test_result_col.csv";
    {
        std::ofstream f(path);
        f << "race_id,horse_id,predicted_finish_time,actual_finish_time,won,win_odds,date,result\n";
        f << "7,1,0.1,0.2,0.0,9.9,2004-11-03,2\n";
        f << "7,2,-0.1,-0.2,1.0,2.7,2004-11-03,1\n";
    }
    auto rows = read_sim_input(path);
    REQUIRE(rows[0].result == 2);
    REQUIRE(rows[1].result == 1);
    std::remove(path.c_str());
}
