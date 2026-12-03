#include "map_particles.hpp"
#include "paths.hpp"
#include "policy.hpp"
#include "search_space.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace aoe;

struct EvalConfig {
    std::vector<std::string> maps = {
        "socotra#0", "salt_marsh#0", "chaos_pit#0", "border_dispute#0",
        "bog_islands#0", "crater_lake#0", "volcanic_island#0", "dorothea_quarry#0"
    };
    int seed = 7200;
    uint32_t planner_seed = 424242;
    double horizon = 3600.0;
    int budget = 8;
    int threads = 8;
    double lookahead = 80.0;
    std::string vector_path = "results_v11/vectors/all_fixes.vec";
    std::string mode = "both";
    std::string out_csv = "results_v11/scouting_pomdp_eval.csv";
};

std::string base_map_name(const std::string& key) {
    auto pos = key.find('#');
    return pos == std::string::npos ? key : key.substr(0, pos);
}

int sample_index_of(const std::string& key) {
    auto pos = key.find('#');
    return pos == std::string::npos ? 0 : std::stoi(key.substr(pos + 1));
}

// Compute explored-tile soft discrepancy between player-visible MapSight and a candidate sibling layout,
// aligned by start offset so starting-TC-relative geometry is scored strictly on explored tiles.
double sight_layout_discrepancy(const MapSight& sight, Point own_anchor, const WorldMap& cand, Point cand_anchor) {
    const int dx = tile_coord(cand_anchor.x) - tile_coord(own_anchor.x);
    const int dy = tile_coord(cand_anchor.y) - tile_coord(own_anchor.y);
    int explored_tiles = 0;
    int terrain_mismatch = 0;
    for (int y = 0; y < sight.height; ++y) {
        for (int x = 0; x < sight.width; ++x) {
            int8_t t = sight.terrain[static_cast<size_t>(y * sight.width + x)];
            if (t < 0) continue;
            ++explored_tiles;
            int cx = x + dx, cy = y + dy;
            bool c_water = (cx >= 0 && cy >= 0 && cx < cand.width && cy < cand.height)
                               ? map_tile_water(cand, cx, cy)
                               : false;
            if (c_water != (t == 1)) ++terrain_mismatch;
        }
    }
    int seen_static = 0, missing_static = 0;
    for (const SeenCluster& cl : sight.clusters) {
        if (!map_static_kind(cl.kind)) continue;
        ++seen_static;
        int cx = cl.x + dx, cy = cl.y + dy;
        bool near_match = false;
        for (int oy = -2; oy <= 2 && !near_match; ++oy) {
            for (int ox = -2; ox <= 2 && !near_match; ++ox) {
                if (map_static_at(cand, cx + ox, cy + oy, cl.kind) != nullptr) near_match = true;
            }
        }
        if (!near_match) ++missing_static;
    }
    double terrain_term = explored_tiles > 0 ? static_cast<double>(terrain_mismatch) / explored_tiles : 0.0;
    double cluster_term = seen_static > 0 ? static_cast<double>(missing_static) / seen_static : 0.0;
    return 4.0 * terrain_term + 2.0 * cluster_term;
}

std::vector<double> posterior_weights(const Simulation& sim, int seat, Point own_anchor,
                                      const std::vector<Simulation>& bank_sims, double& ess_out) {
    MapSight sight = map_sight_from(sim.world, sim.players[seat].fog, sim.players[seat].known);
    std::vector<double> w(bank_sims.size(), 1.0);
    double sum = 0.0;
    for (size_t k = 0; k < bank_sims.size(); ++k) {
        Point cand_anchor = seat == 2 && bank_sims[k].world.has_start2
                                ? bank_sims[k].world.start2
                                : bank_sims[k].world.start1;
        double d = sight_layout_discrepancy(sight, own_anchor, bank_sims[k].world, cand_anchor);
        w[k] = std::exp(-d);
        sum += w[k];
    }
    if (!(sum > 0.0)) {
        std::fill(w.begin(), w.end(), 1.0 / std::max<size_t>(1, w.size()));
        ess_out = static_cast<double>(w.size());
        return w;
    }
    double sq = 0.0;
    for (double& v : w) {
        v /= sum;
        sq += v * v;
    }
    ess_out = sq > 0.0 ? 1.0 / sq : 1.0;
    return w;
}

// Build a non-leaking belief world from `sim` for `seat` using sibling layout `particle_sim`:
// - Overwrites seed, rng, ts_rng, and clears market_price.
// - Strips all unseen resources and replaces unexplored terrain + unseen resources from `particle_sim`.
// - Redacts hidden opponent bank/queues/techs and non-visible opponent units/villagers/buildings.
Simulation make_belief_sim(const Simulation& sim, int seat, Point own_anchor,
                           const Simulation& particle_sim, int planner_draw_seed) {
    Simulation clone = sim;
    clone.seed = planner_draw_seed;
    clone.rng = PyRandom(planner_draw_seed);
    clone.ts_rng.seed(static_cast<uint32_t>(planner_draw_seed));
    clone.market_price.clear();

    const FogMap& fog = sim.players[seat].fog;
    const auto& known = sim.players[seat].known;
    Point cand_anchor = (seat == 2 && particle_sim.world.has_start2)
                            ? particle_sim.world.start2
                            : particle_sim.world.start1;
    const int dx = tile_coord(cand_anchor.x) - tile_coord(own_anchor.x);
    const int dy = tile_coord(cand_anchor.y) - tile_coord(own_anchor.y);

    // Overwrite unexplored terrain from translated sibling particle layout.
    const int W = clone.world.width, H = clone.world.height;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (fog.is_explored(Point{static_cast<double>(x), static_cast<double>(y)})) continue;
            size_t idx = static_cast<size_t>(y * W + x);
            int cx = std::clamp(x + dx, 0, particle_sim.world.width - 1);
            int cy = std::clamp(y + dy, 0, particle_sim.world.height - 1);
            size_t cidx = static_cast<size_t>(cy * particle_sim.world.width + cx);
            if (idx < clone.world.water.size() && cidx < particle_sim.world.water.size())
                clone.world.water[idx] = particle_sim.world.water[cidx];
            if (idx < clone.world.amphibious.size() && cidx < particle_sim.world.amphibious.size())
                clone.world.amphibious[idx] = particle_sim.world.amphibious[cidx];
            if (idx < clone.world.nofarm.size() && cidx < particle_sim.world.nofarm.size())
                clone.world.nofarm[idx] = particle_sim.world.nofarm[cidx];
            if (idx < clone.world.unbuildable.size() && cidx < particle_sim.world.unbuildable.size())
                clone.world.unbuildable[idx] = particle_sim.world.unbuildable[cidx];
        }
    }

    // Remove every unseen resource node; clamp remembered non-visible known nodes to last seen amount.
    std::vector<int> drop_res;
    for (int id : clone.world.resources.order) {
        ResourceNode* rn = clone.world.resources.get(id);
        if (!rn) continue;
        const KnownNode* kn = known.get(id);
        if (!kn) {
            drop_res.push_back(id);
        } else if (!kn->visible) {
            rn->amount = kn->amount;
            rn->alive = kn->alive;
        }
    }
    for (int id : drop_res) clone.world.resources.erase(id);

    // Populate unexplored tiles with translated resources from the sibling particle layout.
    int next_id = std::max(clone.world.next_id, clone.next_entity_id) + 1000;
    for (int id : particle_sim.world.resources.order) {
        const ResourceNode* pr = particle_sim.world.resources.get(id);
        if (!pr) continue;
        int tx = tile_coord(pr->position.x) - dx;
        int ty = tile_coord(pr->position.y) - dy;
        if (tx < 1 || ty < 1 || tx >= W - 1 || ty >= H - 1) continue;
        Point tp{static_cast<double>(tx), static_cast<double>(ty)};
        if (fog.is_explored(tp)) continue;
        size_t idx = static_cast<size_t>(ty * W + tx);
        if (!clone.world.water.empty() && clone.world.water[idx] && pr->kind != "fish") continue;
        if (!clone.world.water.empty() && !clone.world.water[idx] && pr->kind == "fish") continue;
        ResourceNode copy = *pr;
        copy.id = next_id++;
        copy.position = tp;
        if (copy.has_home) copy.home = tp;
        clone.world.resources.set(copy.id, copy);
    }
    clone.world.next_id = std::max(clone.world.next_id, next_id);
    clone.next_entity_id = std::max(clone.next_entity_id, next_id);

    // Redact opponent hidden bank/queues/techs and unseen opponent entities.
    if (clone.n_players >= 2) {
        int opp = 3 - seat;
        FogMap opp_fog = clone.players[opp].fog;
        clone.players[opp] = particle_sim.players[opp];
        clone.players[opp].fog = opp_fog;

        std::vector<int> drop_v;
        for (int id : clone.villagers.order) {
            const Villager* v = clone.villagers.get(id);
            if (v && v->owner == opp && !fog.is_visible(v->position)) drop_v.push_back(id);
        }
        for (int id : drop_v) clone.villagers.erase(id);

        std::vector<int> drop_u;
        for (int id : clone.units.order) {
            const Unit* u = clone.units.get(id);
            if (u && u->owner == opp && !fog.is_visible(u->position)) drop_u.push_back(id);
        }
        for (int id : drop_u) clone.units.erase(id);

        std::vector<int> drop_b;
        for (int id : clone.world.buildings.order) {
            const Building* b = clone.world.buildings.get(id);
            if (b && b->owner == opp && !fog.is_explored(b->position)) drop_b.push_back(id);
        }
        for (int id : drop_b) clone.world.buildings.erase(id);
    }

    clone.world.invalidate();
    return clone;
}

// Purely observable continuation score for `seat` after a lookahead rollout.
double rollout_observable_score(const Simulation& sim, int seat) {
    const Player& p = sim.players[seat];
    double s = (p.stock[0] + p.stock[1] + p.stock[2] + p.stock[3]) / 500.0;
    int vills = 0;
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (v && v->owner == seat) ++vills;
    }
    s += 0.25 * vills;
    if (p.age == "feudal") s += 1.5;
    else if (p.age == "castle") s += 3.5;
    else if (p.age == "imperial") s += 6.0;
    if (p.wonder_done_at >= 0) s += 20.0;

    int food_n = 0, wood_n = 0, gold_n = 0, stone_n = 0;
    for (int id : p.known.order) {
        const KnownNode* kn = p.known.get(id);
        if (!kn || !kn->alive || !(kn->amount > 0)) continue;
        if (kn->kind == "sheep" || kn->kind == "boar" || kn->kind == "deer" ||
            kn->kind == "berries" || kn->kind == "berry" || kn->kind == "fish")
            ++food_n;
        else if (kn->kind == "wood" || kn->kind == "tree")
            ++wood_n;
        else if (kn->kind == "gold")
            ++gold_n;
        else if (kn->kind == "stone")
            ++stone_n;
    }
    s += 0.05 * std::min(food_n, 16) + 0.04 * std::min(gold_n, 8) +
         0.04 * std::min(stone_n, 8) + 0.01 * std::min(wood_n, 30) +
         0.25 * p.fog.explored_fraction();
    return s;
}

std::vector<std::string> candidate_actions(Policy& pol, Simulation& sim, const std::string& prior_act) {
    std::vector<std::string> out;
    auto push_unique = [&](const std::string& act) {
        if (act.empty() || !pol.legal(sim, act)) return;
        if (std::find(out.begin(), out.end(), act) == out.end()) out.push_back(act);
    };
    push_unique(prior_act);
    for (const char* act : {"scout", "water_scout", "push_deer", "sheep_scout", "sheep_to_tc",
                            "lumber_camp", "mill", "mining_camp"}) {
        push_unique(act);
    }
    if (out.empty()) out.push_back("noop");
    return out;
}

int sample_index(std::mt19937& rng, const std::vector<double>& weights) {
    std::discrete_distribution<int> dist(weights.begin(), weights.end());
    return dist(rng);
}

std::string select_qmdp_or_pomcp(bool is_qmdp, const Simulation& sim, const Policy& pol, int seat,
                                 Point own_anchor, const std::vector<Simulation>& bank_sims,
                                 const std::vector<double>& weights, std::mt19937& planner_rng,
                                 int budget, double lookahead, int& sim_calls) {
    Policy probe_pol = pol;
    Simulation& nonconst_sim = const_cast<Simulation&>(sim);
    std::string prior_act = probe_pol.prior_action(nonconst_sim);
    auto actions = candidate_actions(probe_pol, nonconst_sim, prior_act);
    if (actions.size() <= 1 || budget <= 0 || bank_sims.empty()) return actions.front();

    const int A = static_cast<int>(actions.size());
    std::vector<int> visits(A, 0);
    std::vector<double> totals(A, 0.0);

    for (int s = 0; s < budget; ++s) {
        int a_idx = 0;
        if (is_qmdp) {
            a_idx = s % A;
        } else {
            int unvisited = -1;
            for (int i = 0; i < A; ++i) {
                if (visits[i] == 0) {
                    unvisited = i;
                    break;
                }
            }
            if (unvisited >= 0) {
                a_idx = unvisited;
            } else {
                double best_uct = -1e300;
                double log_total = std::log(static_cast<double>(s));
                for (int i = 0; i < A; ++i) {
                    double mean = totals[i] / visits[i];
                    double uct = mean + 0.7 * std::sqrt(log_total / visits[i]);
                    if (uct > best_uct) {
                        best_uct = uct;
                        a_idx = i;
                    }
                }
            }
        }
        int k = sample_index(planner_rng, weights);
        int draw_seed = static_cast<int>(planner_rng() & 0x3fffffffu) + 1;
        Simulation clone = make_belief_sim(sim, seat, own_anchor, bank_sims[k], draw_seed);
        Policy c_pol = pol;
        c_pol.execute(clone, actions[a_idx]);
        if (is_qmdp) {
            // QMDP approximation: assumes hidden particle map becomes revealed after root action.
            clone.fog_enabled = false;
        }
        Policy opp_pol = Policy::prior_rule();
        if (clone.n_players >= 2) opp_pol.player = 3 - seat;
        double end_t = std::min(3600.0, clone.time + lookahead);
        clone.run_until(end_t, [&](Simulation& st) {
            c_pol.update(st);
            if (st.n_players >= 2) opp_pol.update(st);
        }, true);
        ++sim_calls;
        visits[a_idx] += 1;
        totals[a_idx] += rollout_observable_score(clone, seat);
    }

    int best = 0;
    double best_mean = visits[0] > 0 ? totals[0] / visits[0] : -1e300;
    for (int i = 1; i < A; ++i) {
        if (visits[i] == 0) continue;
        double mean = totals[i] / visits[i];
        if (mean > best_mean + 1e-9) {
            best_mean = mean;
            best = i;
        }
    }
    return actions[best];
}

struct RowResult {
    std::string mode;
    std::string map_key;
    int seed = 0;
    int seat = 1;
    std::string arm;
    bool deployable = true;
    int winner = -1;
    int race_ret = 0;
    double arm_wonder_s = -1;
    double opp_wonder_s = -1;
    double censored_time_s = 3600;
    double feudal_s = -1;
    double castle_s = -1;
    double imperial_s = -1;
    double explored_240 = 0;
    double explored_final = 0;
    double ess_120 = 0;
    int decisions_changed = 0;
    int sim_calls = 0;
    double mean_decision_ms = 0;
    double total_wall_ms = 0;
};

RowResult run_single_cell(const EvalConfig& cfg, const std::array<double, NCOORD>& vec,
                          const std::string& map_key, int players, int arm_seat,
                          const std::string& arm, const std::vector<Simulation>& bank_sims) {
    const auto wall_t0 = std::chrono::steady_clock::now();
    const bool fog_on = (arm != "full_map_oracle");
    Simulation sim(cfg.seed, 0.5, 120, players, "none", -1, fog_on, false,
                   AOE2_REVISED_DIR "/data/mechanics.json", map_key);
    sim.victory_mode = "wonder_race";

    std::array<Policy, 3> pols;
    for (int p = 1; p <= players; ++p) {
        pols[p] = Policy::boom_rule();
        pols[p].player = p;
        apply_search_vector(pols[p], vec.data());
    }

    Point own_anchor = (arm_seat == 2 && sim.world.has_start2) ? sim.world.start2 : sim.world.start1;
    std::mt19937 planner_rng(cfg.planner_seed + static_cast<uint32_t>(arm_seat * 101));

    const std::array<double, 7> checkpoints = {0.0, 40.0, 80.0, 120.0, 160.0, 200.0, 240.0};
    size_t next_cp = 0;
    bool recorded_240 = false;
    double explored_240 = 0.0;
    double ess_120 = static_cast<double>(bank_sims.size());
    int decisions_changed = 0;
    int sim_calls = 0;
    double decision_ms_sum = 0.0;
    int decision_count = 0;

    while (sim.time < cfg.horizon - 1e-9 && sim.winner < 0) {
        if (!recorded_240 && sim.time >= 240.0 - 1e-9) {
            explored_240 = sim.players[arm_seat].fog.explored_fraction();
            recorded_240 = true;
        }
        if (next_cp < checkpoints.size() && sim.time >= checkpoints[next_cp] - 1e-9) {
            double cp_t = checkpoints[next_cp++];
            if (std::fabs(cp_t - 120.0) < 1e-6) {
                if (!fog_on) {
                    ess_120 = 1.0;
                } else if (arm == "scripted_scout") {
                    double tmp_ess = 0.0;
                    posterior_weights(sim, arm_seat, own_anchor, bank_sims, tmp_ess);
                    ess_120 = tmp_ess;
                }
            }
            const auto dt0 = std::chrono::steady_clock::now();
            std::string base_act = pols[arm_seat].prior_action(sim);
            if (arm == "particle_qmdp" || arm == "pomcp") {
                double ess_now = static_cast<double>(bank_sims.size());
                std::vector<double> w = posterior_weights(sim, arm_seat, own_anchor, bank_sims, ess_now);
                if (std::fabs(cp_t - 120.0) < 1e-6) ess_120 = ess_now;
                std::string chosen_act = select_qmdp_or_pomcp(
                    arm == "particle_qmdp", sim, pols[arm_seat], arm_seat,
                    own_anchor, bank_sims, w, planner_rng,
                    cfg.budget, cfg.lookahead, sim_calls);
                if (chosen_act != base_act) {
                    ++decisions_changed;
                    pols[arm_seat].execute(sim, chosen_act);
                }
            }
            decision_ms_sum += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - dt0).count();
            ++decision_count;
        }
        for (int p = 1; p <= players; ++p) pols[p].update(sim);
        sim.step();
    }
    if (!recorded_240) explored_240 = sim.players[arm_seat].fog.explored_fraction();

    RowResult r;
    r.mode = players == 1 ? "solo" : "1v1";
    r.map_key = map_key;
    r.seed = cfg.seed;
    r.seat = arm_seat;
    r.arm = arm;
    r.deployable = fog_on;
    r.winner = sim.winner;
    r.arm_wonder_s = sim.players[arm_seat].wonder_done_at;
    r.opp_wonder_s = players == 2 ? sim.players[3 - arm_seat].wonder_done_at : -1.0;
    r.censored_time_s = r.arm_wonder_s >= 0 ? r.arm_wonder_s : cfg.horizon;
    r.feudal_s = sim.players[arm_seat].age_completed_at[0];
    r.castle_s = sim.players[arm_seat].age_completed_at[1];
    r.imperial_s = sim.players[arm_seat].age_completed_at[2];
    r.explored_240 = explored_240;
    r.explored_final = sim.players[arm_seat].fog.explored_fraction();
    r.ess_120 = ess_120;
    r.decisions_changed = decisions_changed;
    r.sim_calls = sim_calls;
    r.mean_decision_ms = decision_count > 0 ? decision_ms_sum / decision_count : 0.0;
    r.total_wall_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - wall_t0).count();

    if (players == 2) {
        if (r.arm_wonder_s == r.opp_wonder_s) r.race_ret = 0;
        else if (r.arm_wonder_s < 0) r.race_ret = -1;
        else if (r.opp_wonder_s < 0) r.race_ret = 1;
        else r.race_ret = r.arm_wonder_s < r.opp_wonder_s ? 1 : -1;
    } else {
        r.race_ret = r.arm_wonder_s >= 0 ? 1 : 0;
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    EvalConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--maps") {
            cfg.maps.clear();
            std::stringstream ss(next());
            std::string item;
            while (std::getline(ss, item, ','))
                if (!item.empty()) cfg.maps.push_back(item);
        } else if (arg == "--seed") cfg.seed = std::stoi(next());
        else if (arg == "--planner-seed") cfg.planner_seed = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--horizon") cfg.horizon = std::stod(next());
        else if (arg == "--budget") cfg.budget = std::stoi(next());
        else if (arg == "--threads") cfg.threads = std::max(1, std::stoi(next()));
        else if (arg == "--lookahead") cfg.lookahead = std::stod(next());
        else if (arg == "--vector") cfg.vector_path = next();
        else if (arg == "--mode") cfg.mode = next();
        else if (arg == "--out") cfg.out_csv = next();
        else throw std::runtime_error("unknown option " + arg);
    }

    std::array<double, NCOORD> vec;
    if (!read_vector_file(cfg.vector_path, vec.data()))
        throw std::runtime_error("cannot read vector " + cfg.vector_path);

    std::ofstream out(cfg.out_csv);
    if (!out) throw std::runtime_error("cannot open output CSV " + cfg.out_csv);
    out << std::fixed << std::setprecision(4);
    out << "mode,editor_map,seed,seat,arm,deployable,winner,race_return,arm_wonder_s,opp_wonder_s,"
           "censored_time_s,feudal_s,castle_s,imperial_s,explored_240s,explored_final,belief_ess_120s,"
           "decisions_changed,sim_calls,mean_decision_ms,total_wall_ms\n";

    const std::array<const char*, 4> arms = {"scripted_scout", "particle_qmdp", "pomcp", "full_map_oracle"};

    struct Job {
        std::string map_key;
        int players;
        int seat;
        std::string arm;
    };
    std::vector<Job> jobs;
    for (const std::string& map_key : cfg.maps) {
        if (cfg.mode == "solo" || cfg.mode == "both") {
            for (const char* arm : arms) jobs.push_back({map_key, 1, 1, arm});
        }
        if (cfg.mode == "race" || cfg.mode == "both") {
            for (const char* arm : arms) {
                for (int seat : {1, 2}) jobs.push_back({map_key, 2, seat, arm});
            }
        }
    }

    // Warm the static real-map JSON cache once on the main thread before spawning workers.
    if (!jobs.empty()) {
        Simulation warm(cfg.seed, 0.5, 120, 1, "none", -1, true, false,
                        AOE2_REVISED_DIR "/data/mechanics.json", jobs.front().map_key);
    }

    std::vector<RowResult> results(jobs.size());
    size_t cursor = 0;
    std::mutex mu;
    int n_threads = std::min<int>(cfg.threads, static_cast<int>(jobs.size()));
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                size_t idx = 0;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (cursor >= jobs.size()) return;
                    idx = cursor++;
                }
                const Job& jb = jobs[idx];
                const std::string base = base_map_name(jb.map_key);
                const int test_idx = sample_index_of(jb.map_key);
                std::vector<Simulation> bank;
                for (int k = 0; k < 10; ++k) {
                    if (k == test_idx) continue;
                    bank.emplace_back(900000 + k, 0.5, 120, jb.players, "none", -1, true, false,
                                      AOE2_REVISED_DIR "/data/mechanics.json", base + "#" + std::to_string(k));
                }
                RowResult r = run_single_cell(cfg, vec, jb.map_key, jb.players, jb.seat, jb.arm, bank);
                results[idx] = r;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    std::cout << "[" << (idx + 1) << "/" << jobs.size() << " " << r.mode << "] "
                              << r.map_key << " seat=" << r.seat << " arm=" << r.arm
                              << " wonder=" << r.arm_wonder_s << " ret=" << r.race_ret
                              << " chg=" << r.decisions_changed << " calls=" << r.sim_calls
                              << " ms=" << r.mean_decision_ms << std::endl;
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    for (const RowResult& r : results) {
        out << r.mode << ',' << r.map_key << ',' << r.seed << ',' << r.seat << ','
            << r.arm << ',' << (r.deployable ? 1 : 0) << ',' << r.winner << ',' << r.race_ret << ','
            << r.arm_wonder_s << ',' << r.opp_wonder_s << ',' << r.censored_time_s << ','
            << r.feudal_s << ',' << r.castle_s << ',' << r.imperial_s << ','
            << r.explored_240 << ',' << r.explored_final << ',' << r.ess_120 << ','
            << r.decisions_changed << ',' << r.sim_calls << ',' << r.mean_decision_ms << ','
            << r.total_wall_ms << '\n';
    }
    return 0;
}
