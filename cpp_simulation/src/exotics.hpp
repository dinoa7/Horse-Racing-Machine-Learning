#pragma once
#include <string>
#include <vector>
#include "csv_io.hpp"
#include "simulation.hpp"

// One candidate combination for an exotic bet in one race.
struct ExoticRow {
    std::string race_id;
    std::string bet_type;     // quinella | exacta | trio | tierce
    std::string combination;  // horse ids joined by '-', in finishing order for ordered bets
    double probability;
    int hit;                  // 1 if this combination was the actual result, -1 if unknown
};

// How well the model ranks combinations for one bet type.
struct ExoticSummary {
    std::string bet_type;
    int races = 0;             // races with a known finishing order
    double top1_hit_rate = 0;  // model's most likely combination was the result
    double top5_hit_rate = 0;  // result was among the model's five most likely
    double mean_prob_actual = 0;   // average probability given to what happened
    double uniform_prob = 0;       // the same for "every combination equally likely"
};

// The `top_k` most likely combinations per bet type for one race, most likely
// first. Uses HorseEntry::result (1, 2, 3) for the actual outcome when present.
std::vector<ExoticRow> top_exotics(
    const std::string& race_id,
    const std::vector<HorseEntry>& horses,
    const RaceSim& sim,
    int top_k
);

std::vector<ExoticSummary> summarize_exotics(
    const std::vector<Race>& races,
    const std::vector<RaceSim>& sims
);

void write_exotics(const std::string& path, const std::vector<ExoticRow>& rows);
