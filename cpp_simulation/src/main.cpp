#include <chrono>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "csv_io.hpp"
#include "exotics.hpp"
#include "metrics.hpp"
#include "simulation.hpp"

static void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n\n"
        << "Options:\n"
        << "  --input      PATH   sim_input.csv path  "
           "(default: ../../general_dataset/sim_input.csv)\n"
        << "  --output     PATH   output CSV path     "
           "(default: ../../general_dataset/sim_output.csv)\n"
        << "  --sigma      FLOAT  residual std dev in seconds (overrides --sigma-file)\n"
        << "  --sigma-file PATH   file containing residual sigma "
           "(default: ../../general_dataset/residual_sigma.txt)\n"
        << "  --trials     N      Monte Carlo trials per race (default: 10000)\n"
        << "  --seed       N      RNG seed for reproducibility  (default: 42)\n"
        << "  --exotics    PATH   also write the most likely quinella/exacta/trio/tierce\n"
           "                      combinations per race to this CSV (default: off)\n"
        << "  --exotics-top N     combinations kept per race and bet type (default: 5)\n"
        << "  --threads    N      worker threads (default: 0 = all cores; results do not depend on N)\n"
        << "  --help              Print this message\n";
}

int main(int argc, char* argv[]) {
    std::string input_path  = "../../general_dataset/sim_input.csv";
    std::string output_path = "../../general_dataset/sim_output.csv";
    std::string sigma_file  = "../../general_dataset/residual_sigma.txt";
    double      sigma       = -1.0;   // sentinel: read from file
    int         n_trials    = 10000;
    uint64_t    seed        = 42;
    int         n_threads   = 0;      // 0 = hardware_concurrency
    std::string exotics_path;         // empty = do not write
    int         exotics_top = 5;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        if (i + 1 >= argc) {
            std::cerr << "Missing value for argument: " << arg << "\n";
            return 1;
        }
        if      (arg == "--input")      input_path  = argv[++i];
        else if (arg == "--output")     output_path = argv[++i];
        else if (arg == "--sigma")      sigma       = std::stod(argv[++i]);
        else if (arg == "--sigma-file") sigma_file  = argv[++i];
        else if (arg == "--trials")     n_trials    = std::stoi(argv[++i]);
        else if (arg == "--seed")       seed        = std::stoull(argv[++i]);
        else if (arg == "--threads")    n_threads   = std::stoi(argv[++i]);
        else if (arg == "--exotics")    exotics_path = argv[++i];
        else if (arg == "--exotics-top") exotics_top = std::stoi(argv[++i]);
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    try {
        if (sigma < 0.0) {
            sigma = read_residual_sigma(sigma_file);
            std::cout << "Residual sigma: " << sigma << " s  (loaded from " << sigma_file << ")\n";
        } else {
            std::cout << "Residual sigma: " << sigma << " s  (from --sigma flag)\n";
        }

        auto entries = read_sim_input(input_path);
        std::cout << "Loaded " << entries.size() << " horse entries from " << input_path << "\n";

        // Group entries by race (std::map keeps a stable race order).
        std::map<std::string, std::vector<HorseEntry>> by_race;
        for (auto& e : entries) {
            by_race[e.race_id].push_back(e);
        }
        std::vector<Race> races(by_race.begin(), by_race.end());
        std::cout << "Races: " << races.size()
                  << "  |  Trials per race: " << n_trials
                  << "  |  Seed: " << seed << "\n";

        auto t0 = std::chrono::steady_clock::now();
        auto sims = simulate_all_order(races, sigma, n_trials, seed, n_threads);
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        unsigned hw = std::thread::hardware_concurrency();
        std::cout << "Simulated in " << secs << " s using "
                  << (n_threads > 0 ? n_threads : static_cast<int>(hw > 0 ? hw : 1))
                  << " thread(s)\n\n";

        std::vector<SimResult> all_results;
        all_results.reserve(entries.size());
        for (size_t r = 0; r < races.size(); ++r) {
            const auto& [race_id, horses] = races[r];
            const auto& sim = sims[r];
            for (size_t i = 0; i < horses.size(); ++i) {
                all_results.push_back({
                    race_id,
                    horses[i].horse_id,
                    sim.p_win(static_cast<int>(i)),
                    horses[i].won,
                    horses[i].win_odds,
                    sim.p_top2(static_cast<int>(i)),
                    sim.p_top3(static_cast<int>(i))
                });
            }
        }

        write_sim_output(output_path, all_results);
        std::cout << "Results written to " << output_path << "\n";

        auto m = compute_metrics(all_results);
        std::cout << "\n--- Metrics (" << m.n_races << " races, "
                  << m.n_horses << " horse-race rows) ---\n";
        std::cout << "Top-1 accuracy : " << m.top1_accuracy * 100.0 << "%\n";
        std::cout << "Brier score    : " << m.brier_score << "\n";
        std::cout << "Log loss       : " << m.log_loss << "\n";

        report_ev_bets(all_results);

        auto exotic = summarize_exotics(races, sims);
        if (!exotic.empty() && exotic[0].races > 0) {
            std::cout << "\n--- Exotic bets (" << exotic[0].races << " races with a known finishing order) ---\n";
            std::cout << "type      top-1 hit  top-5 hit  mean P(actual)  uniform P\n";
            for (const auto& e : exotic) {
                std::printf("%-9s %8.2f%%  %8.2f%%  %14.5f  %9.5f\n", e.bet_type.c_str(),
                            100.0 * e.top1_hit_rate, 100.0 * e.top5_hit_rate,
                            e.mean_prob_actual, e.uniform_prob);
            }
        } else {
            std::cout << "\n(No finishing positions in the input, so exotic bets are not scored.)\n";
        }
        if (!exotics_path.empty()) {
            std::vector<ExoticRow> rows;
            for (size_t r = 0; r < races.size(); ++r) {
                auto top = top_exotics(races[r].first, races[r].second, sims[r], exotics_top);
                rows.insert(rows.end(), top.begin(), top.end());
            }
            write_exotics(exotics_path, rows);
            std::cout << "Exotic combinations written to " << exotics_path << "\n";
        }

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
