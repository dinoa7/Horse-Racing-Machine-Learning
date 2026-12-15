#include "exotics.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace {

struct Combo {
    std::array<int, 3> idx;  // runner positions; idx[2] unused for 2-horse bets
    double p;
};

// Positions of the actual 1st, 2nd and 3rd, or -1 when not known.
std::array<int, 3> actual_top3(const std::vector<HorseEntry>& horses) {
    std::array<int, 3> top{-1, -1, -1};
    std::array<int, 3> count{0, 0, 0};
    for (size_t i = 0; i < horses.size(); ++i) {
        int r = horses[i].result;
        if (r >= 1 && r <= 3) { top[r - 1] = static_cast<int>(i); ++count[r - 1]; }
    }
    // Dead heats (two runners sharing a position) make the result ambiguous.
    for (int r = 0; r < 3; ++r) if (count[r] != 1) top[r] = -1;
    return top;
}

std::vector<Combo> all_combos(const RaceSim& s, const std::string& type) {
    std::vector<Combo> out;
    const int n = s.n;
    if (type == "exacta") {
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
            if (i != j) out.push_back({{i, j, -1}, s.p_exacta(i, j)});
    } else if (type == "quinella") {
        for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j)
            out.push_back({{i, j, -1}, s.p_quinella(i, j)});
    } else if (type == "tierce" && !s.tierce.empty()) {
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k)
            if (i != j && j != k && i != k) out.push_back({{i, j, k}, s.p_tierce(i, j, k)});
    } else if (type == "trio" && !s.tierce.empty()) {
        for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) for (int k = j + 1; k < n; ++k)
            out.push_back({{i, j, k}, s.p_trio(i, j, k)});
    }
    return out;
}

bool is_hit(const Combo& c, const std::string& type, const std::array<int, 3>& act) {
    if (type == "exacta")   return c.idx[0] == act[0] && c.idx[1] == act[1];
    if (type == "quinella") return (c.idx[0] == act[0] && c.idx[1] == act[1]) ||
                                   (c.idx[0] == act[1] && c.idx[1] == act[0]);
    if (type == "tierce")   return c.idx[0] == act[0] && c.idx[1] == act[1] && c.idx[2] == act[2];
    std::array<int, 3> a = c.idx, b = act;  // trio: same set
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

bool known(const std::string& type, const std::array<int, 3>& act) {
    bool two = act[0] >= 0 && act[1] >= 0;
    return (type == "exacta" || type == "quinella") ? two : (two && act[2] >= 0);
}

void sort_desc(std::vector<Combo>& v) {
    // stable_sort keeps enumeration order on equal probability, so output is deterministic.
    std::stable_sort(v.begin(), v.end(), [](const Combo& a, const Combo& b) { return a.p > b.p; });
}

const char* const TYPES[] = {"quinella", "exacta", "trio", "tierce"};

}  // namespace

std::vector<ExoticRow> top_exotics(
    const std::string& race_id,
    const std::vector<HorseEntry>& horses,
    const RaceSim& sim,
    int top_k
) {
    std::vector<ExoticRow> rows;
    const auto act = actual_top3(horses);
    for (const char* type : TYPES) {
        auto combos = all_combos(sim, type);
        sort_desc(combos);
        const bool have_actual = known(type, act);
        const int width = (std::string(type) == "exacta" || std::string(type) == "quinella") ? 2 : 3;
        for (int r = 0; r < top_k && r < static_cast<int>(combos.size()); ++r) {
            std::string name;
            for (int w = 0; w < width; ++w) {
                if (w) name += "-";
                name += horses[combos[r].idx[w]].horse_id;
            }
            rows.push_back({race_id, type, name, combos[r].p,
                            have_actual ? (is_hit(combos[r], type, act) ? 1 : 0) : -1});
        }
    }
    return rows;
}

std::vector<ExoticSummary> summarize_exotics(
    const std::vector<Race>& races,
    const std::vector<RaceSim>& sims
) {
    std::vector<ExoticSummary> out;
    for (const char* type : TYPES) {
        ExoticSummary s;
        s.bet_type = type;
        double top1 = 0, top5 = 0, p_act = 0, p_uni = 0;
        for (size_t r = 0; r < races.size(); ++r) {
            const auto act = actual_top3(races[r].second);
            if (!known(type, act)) continue;
            auto combos = all_combos(sims[r], type);
            if (combos.empty()) continue;
            sort_desc(combos);
            ++s.races;
            p_uni += 1.0 / combos.size();
            for (size_t c = 0; c < combos.size(); ++c) {
                if (!is_hit(combos[c], type, act)) continue;
                p_act += combos[c].p;
                if (c == 0) top1 += 1;
                if (c < 5)  top5 += 1;
                break;
            }
        }
        if (s.races > 0) {
            s.top1_hit_rate    = top1 / s.races;
            s.top5_hit_rate    = top5 / s.races;
            s.mean_prob_actual = p_act / s.races;
            s.uniform_prob     = p_uni / s.races;
        }
        out.push_back(s);
    }
    return out;
}

void write_exotics(const std::string& path, const std::vector<ExoticRow>& rows) {
    std::ofstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open exotics file for writing: " + path);
    }
    file << "race_id,bet_type,combination,probability,hit\n";
    file << std::fixed << std::setprecision(6);
    for (const auto& r : rows) {
        file << r.race_id << "," << r.bet_type << "," << r.combination << ","
             << r.probability << "," << r.hit << "\n";
    }
}
