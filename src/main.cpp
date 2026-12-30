#include "paths.hpp"
#include "online_ch9.hpp"
#include "policy.hpp"
#include "policy_grad.hpp"
#include "prior_override.hpp"
#include "rl_chapter.hpp"
#include "rl_train.hpp"
#include "snapshot.hpp"
#include "sha256.hpp"
#include "game_ledger.hpp"
#include "scoring_mode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_set>
#include <atomic>
#include <sstream>
#include <thread>
#include <vector>
#include <map>
#include <mutex>
#include <random>

using namespace aoe;

static const char* MECH = AOE2_REVISED_DIR "/data/mechanics.json";
// Empty means the seed generator. Set from --map before a command runs.
static std::string g_named_map;

static void print_missing_age_buildings(const Simulation& sim) {
    const Player& p = sim.players[1];
    std::unordered_set<std::string> have;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->complete()) have.insert(b->kind);
    }
    std::string next;
    if (p.age == "dark") next = "feudal_age";
    else if (p.age == "feudal") next = "castle_age";
    else if (p.age == "castle") next = "imperial_age";
    if (next.empty()) {
        std::cout << "missing_age_buildings none\n";
        std::cout << "age_requirement_met 1\n";
        return;
    }
    const Json& req = sim.mechanics["age_requirements"][next];
    int n_any = 0;
    bool any_or = false;
    std::string missing;
    auto add_missing = [&](const std::string& name) {
        if (!missing.empty()) missing += ",";
        missing += name;
    };
    if (req.has("any_two_of")) {
        for (const Json& item : req["any_two_of"].a) {
            if (have.count(item.s)) ++n_any;
            else add_missing(item.s);
        }
    }
    if (req.has("or_any_of")) {
        for (const Json& item : req["or_any_of"].a) {
            if (have.count(item.s)) any_or = true;
            else add_missing(item.s);
        }
    }
    if (missing.empty()) missing = "none";
    std::cout << "missing_age_buildings " << missing << "\n";
    std::cout << "age_requirement_met " << ((n_any >= 2 || any_or) ? 1 : 0) << "\n";
}

static std::string event_blob(const Simulation& sim) {
    std::string s;
    s.reserve(sim.events.size() * 32);
    for (auto& e : sim.events) {
        long long micros = py_round_int(e.time * 1000000.0);
        s += e.kind;
        s += '\t';
        s += std::to_string(micros);
        s += '\t';
        s += e.actor;
        s += '\n';
    }
    return s;
}

static double age_time(const Simulation& sim, const std::string& kind, const std::string& research) {
    for (auto& e : sim.events)
        if (e.kind == kind && e.research == research) return e.time;
    return -1;
}

static void print_summary(const Simulation& sim) {
    const Player& p = sim.players[1];
    int nv = 0;
    for (int id : sim.villagers.order)
        if (const Villager* v = sim.villagers.get(id); v && v->owner == 1) ++nv;
    auto show = [&](const char* label, const std::string& kind, const std::string& research) {
        double t = age_time(sim, kind, research);
        std::cout << label << " ";
        if (t < 0) std::cout << "none\n";
        else std::cout << t << "\n";
    };
    show("feudal_click", "research_started", "feudal_age");
    show("feudal_done", "research_completed", "feudal_age");
    show("castle_click", "research_started", "castle_age");
    show("castle_done", "research_completed", "castle_age");
    std::cout << std::setprecision(17);
    std::cout << "end_time " << sim.time << "\n";
    std::cout << "villagers " << nv << "\n";
    std::cout << "food " << p.stock[0] << "\n";
    std::cout << "wood " << p.stock[1] << "\n";
    std::cout << "gold " << p.stock[2] << "\n";
    std::cout << "stone " << p.stock[3] << "\n";
    std::cout << "age " << p.age << "\n";
    std::cout << "victory_mode " << sim.victory_mode << "\n";
    std::cout << "players " << sim.n_players << "\n";
    // Player 1's lines above stay as they are. Extra seats get one line so an eight-player result names every slot.
    if (sim.n_players > 1) {
        for (int pid = 1; pid <= sim.n_players; ++pid) {
            const Player& seat = sim.players[pid];
            int nseat = 0;
            for (int id : sim.villagers.order)
                if (const Villager* v = sim.villagers.get(id); v && v->owner == pid) ++nseat;
            int towns = 0, wonders = 0;
            for (int id : sim.world.buildings.order) {
                const Building* b = sim.world.buildings.get(id);
                if (!b || b->owner != pid || !b->complete()) continue;
                if (b->kind == "town_center") ++towns;
                if (b->kind == "wonder") ++wonders;
            }
            std::cout << "seat " << pid << " villagers " << nseat << " food " << seat.stock[0] << " wood " << seat.stock[1]
                      << " gold " << seat.stock[2] << " stone " << seat.stock[3] << " age " << seat.age
                      << " population " << sim.population(pid) << " pop_cap " << sim.pop_cap(pid)
                      << " town_center " << towns << " wonder " << wonders << " wonder_done ";
            if (seat.wonder_done_at < 0) std::cout << "none\n";
            else std::cout << seat.wonder_done_at << "\n";
        }
    }
    std::cout << "winner " << sim.winner << "\n";
    int wonders = 0;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "wonder") ++wonders;
    }
    std::cout << "wonder_buildings " << wonders << "\n";
    std::cout << "wonder_done ";
    if (p.wonder_done_at < 0) std::cout << "none\n";
    else std::cout << p.wonder_done_at << "\n";
    std::cout << "population " << sim.population(1) << "\n";
    std::cout << "pop_cap " << sim.pop_cap(1) << "\n";
    int town_centers = 0;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "town_center" && b->complete()) ++town_centers;
    }
    std::cout << "town_center " << town_centers << "\n";
    int boars = 0, boars_alive = 0, boar_events = 0;
    for (int id : sim.world.resources.order) {
        const ResourceNode* node = sim.world.resources.get(id);
        if (!node || node->kind != "boar") continue;
        ++boars;
        if (node->alive) ++boars_alive;
    }
    for (const Event& e : sim.events)
        if (e.kind == "boar_aggro" || e.kind == "boar_hit") ++boar_events;
    std::cout << "boars " << boars << "\n";
    std::cout << "boars_alive " << boars_alive << "\n";
    std::cout << "boar_events " << boar_events << "\n";
    std::cout << "legacy_gather_reach " << (sim.legacy_gather_reach ? 1 : 0) << "\n";
    std::cout << "tick_s " << sim.tick_seconds << "\n";
    print_missing_age_buildings(sim);
    std::string blob = event_blob(sim);
    if (const char* log = std::getenv("AOE_EVENT_LOG")) { std::ofstream(log) << blob; }  // parity tooling
    std::cout << "events " << sim.events.size() << "\n";
    std::cout << "sha256 " << sha256(blob) << "\n";
    write_end_snapshot_if_set(sim);
}

static void usage() {
    std::cerr << "usage: aoe2sim prior|boom|mcts|hill|cem|ac|draws|wonder|wondersearch|mapcheck --seed N --seconds S --tick T --legacy 0|1\n";
    std::cerr << "       mcts also takes --sims N --interval S --lookahead S --depth N\n";
    std::cerr << "       macroeval mcts/acmcts also take --mcts-c C --lookahead S --depth N, and --interval S for every method\n";
    std::cerr << "       macroeval ac/acmcts take --actor-reward cpp|cpp_takeback (default cpp keeps the age rewards on the last step)\n";
    std::cerr << "       prior, boom, hill, cem, mcts, and ac take --wonder: wonder_race, 3600 s unless --seconds is set, do not stop at Imperial\n";
    std::cerr << "       wonder, prior, boom, mcts, ac, hill, cem, and wondersearch take --map name\n";
    std::cerr << "       wonder writes one start-vector wonder_race game; --out path.json\n";
    std::cerr << "       wondersearch --method hill|cem|fd|regression|restricted|all\n";
    std::cerr << "         scores (horizon - wonder_time) / horizon on the build-order box, including extra Town Centers\n";
    std::cerr << "       hill --wonder --eval, cem --wonder --eval, and wondersearch --method NAME --eval\n";
    std::cerr << "         score the start sheet once on --map. They do not run the search iterations\n";
    std::cerr << "       ac --episodes N plays that many games (default 4)\n";
    std::cerr << "       mapcheck --map name prints the named-map fingerprint\n";
    std::cerr << "       transfer --method random|hill|cem|spsa|reinforce|es --split A|B|all [--train m@s,..] [--test m@s,..]\n";
    std::cerr << "                --coords all|micro|macro --budget N --threads T --out FILE.json  (fit on train, play test)\n";
    std::cerr << "       playtasks --split A|B|all [--vector FILE] [--civ NAME] --out FILE.json  (one vector on tasks)\n";
    std::cerr << "       macroeval --method prior,rollout_one,forward_two,open_loop_three,branch_bound_two,sampled_successors,mcts,ac,acmcts [--tasks MAP@SEED:CIV,...] [--seconds S] --out FILE.json\n";
    std::cerr << "                [--reach fixed] [--checklist-nudge on|off] [--prior-bonus-init B]  (off: MCTS does not expand the\n";
    std::cerr << "                checklist action first and the ac actor starts with no checklist bonus; default on, bonus 2)\n";
    std::cerr << "       rl --method ml_full|ml_randomized|prioritized_sweeping|rmax|bayesian_mdp|bayes_adaptive|posterior_sampling|q_learning|sarsa|sarsa_lambda|reward_shaping|gradient_q|replay_q|prioritized_replay_q|dyna_q\n";
    std::cerr << "       pg --method full_return|reward_to_go|baseline|natural|trpo|ppo|restricted_actor\n";
    std::cerr << "         plays one wonder_race macro game and applies that update. TRPO is a KL trust region; PPO is a clipped ratio.\n";
}

static double event_time(const Simulation& sim, const std::string& kind, const std::string& research) {
    for (auto& e : sim.events)
        if (e.kind == kind && (research.empty() || e.research == research)) return e.time;
    return -1;
}

static void json_num_or_null(std::ostream& out, double t) {
    if (t < 0) out << "null";
    else out << t;
}

static void write_wonder_json(const std::string& path, const Simulation& sim, double horizon, double wall_s) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("out");
    out << std::setprecision(17);
    const auto& snap = sim.imperial_snap;
    out << "{\"seed\": " << sim.seed
        << ", \"map_kind\": \"generator\", \"water\": \"none\", \"policy\": \"start_vector\""
        << ", \"horizon_s\": " << horizon
        << ", \"tick_s\": " << sim.tick_seconds
        << ", \"legacy_gather_reach\": " << (sim.legacy_gather_reach ? "true" : "false")
        << ", \"fog\": " << (sim.fog_enabled ? "true" : "false")
        << ", \"victory_mode\": \"wonder_race\""
        << ", \"engine\": \"cpp\""
        << ", \"end_time\": " << sim.time
        << ", \"feudal_age\": ";
    json_num_or_null(out, event_time(sim, "research_completed", "feudal_age"));
    out << ", \"castle_age\": ";
    json_num_or_null(out, event_time(sim, "research_completed", "castle_age"));
    out << ", \"imperial_age\": ";
    json_num_or_null(out, event_time(sim, "research_completed", "imperial_age"));
    out << ", \"wonder\": ";
    json_num_or_null(out, event_time(sim, "wonder_completed", ""));
    out << ", \"imperial_snapshot\": ";
    if (!snap.set) {
        out << "null";
    } else {
        out << "{\"time\": " << snap.time
            << ", \"gathered\": {\"food\": " << snap.gathered[0]
            << ", \"wood\": " << snap.gathered[1]
            << ", \"gold\": " << snap.gathered[2]
            << ", \"stone\": " << snap.gathered[3]
            << "}, \"villagers\": " << snap.villagers
            << ", \"explored_fraction\": " << snap.explored
            << ", \"buildings_complete\": " << snap.buildings << "}";
    }
    out << ", \"wall_s\": " << wall_s << "}\n";
}

struct Sheet {
    int lumber = 6, mill = 10, barracks = 16, farm = 22;
};

static int play_sheet(int seed, double seconds, double tick, int legacy, Sheet s) {
    MacroEnv env(seed, seconds, tick, legacy != 0, MECH, g_named_map);
    env.pol.lumber_at = s.lumber;
    env.pol.mill_at = s.mill;
    env.pol.barracks_at = s.barracks;
    env.pol.farm_at = s.farm;
    env.run_prior(seconds);
    int nv = 0;
    for (int id : env.sim.villagers.order)
        if (const Villager* v = env.sim.villagers.get(id); v && v->owner == 1) ++nv;
    return nv;
}

static void run_hill(int seed, double seconds, double tick, int legacy) {
    Sheet base;
    int best = play_sheet(seed, seconds, tick, legacy, base);
    Sheet best_s = base;
    int deltas[4] = {-2, 2};
    for (int dim = 0; dim < 4; ++dim) {
        for (int d : deltas) {
            Sheet s = base;
            int* slot = dim == 0 ? &s.lumber : dim == 1 ? &s.mill : dim == 2 ? &s.barracks : &s.farm;
            *slot = std::max(0, *slot + d);
            int score = play_sheet(seed, seconds, tick, legacy, s);
            if (score > best) {
                best = score;
                best_s = s;
            }
        }
    }
    std::cout << "best_villagers " << best << "\n";
    std::cout << "sheet " << best_s.lumber << " " << best_s.mill << " " << best_s.barracks << " " << best_s.farm << "\n";
    std::cout << "games 9\n";
}

static void run_cem(int seed, double seconds, double tick, int legacy) {
    PyRandom rng(seed);
    Sheet base;
    double mu[4] = {6, 10, 16, 22};
    int order[8];
    int scores[8];
    for (int i = 0; i < 8; ++i) {
        Sheet s = base;
        s.lumber = std::max(0, (int)py_round_int(mu[0] + rng.gauss(0.0, 2.0)));
        s.mill = std::max(0, (int)py_round_int(mu[1] + rng.gauss(0.0, 2.0)));
        s.barracks = std::max(0, (int)py_round_int(mu[2] + rng.gauss(0.0, 2.0)));
        s.farm = std::max(0, (int)py_round_int(mu[3] + rng.gauss(0.0, 2.0)));
        scores[i] = play_sheet(seed, seconds, tick, legacy, s);
        order[i] = i;
    }
    std::sort(order, order + 8, [&](int a, int b) { return scores[a] > scores[b]; });
    std::cout << "elite_villagers " << scores[order[0]] << " " << scores[order[1]] << "\n";
    std::cout << "games 8\n";
}

// Same order as experiments.SEARCH_SPACE. New tasking coordinates are appended.
// Farm and camp placement coordinates are appended after those.
#include "search_space.hpp"
#include "macro_algos.hpp"

// One Wonder game of start_vector. Same construction as wonder_utility: tick 0.5,
// legacy_gather_reach true, fog on. Horizon is the caller's. Not a search iteration.
static void eval_start_sheet(int seed, double horizon) {
    double x[NCOORD];
    start_vector(x);
    Simulation sim(seed, 0.5, 120, 1, "none", -1, true, true, MECH, g_named_map);
    sim.victory_mode = "wonder_race";
    Policy pol = Policy::boom_rule();
    apply_search_vector(pol, x);
    sim.run_until(horizon, [&](Simulation& s) { pol.update(s); }, true);
    print_summary(sim);
    double t = sim.players[1].wonder_done_at;
    double u = t < 0 ? 0.0 : (horizon - t) / horizon;
    std::cout << std::setprecision(17);
    std::cout << "utility " << u << "\n";
    std::cout << "eval start_sheet\n";
}

static int count_town_centers(const Simulation& sim) {
    int n = 0;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "town_center" && b->complete()) ++n;
    }
    return n;
}

// When positive, each Wonder game is printed and the search stops at this many games.
static int g_game_budget = 0;
static int g_games_played = 0;
static int g_logged_legacy = 1;
static int g_match_players = 1;
static std::string g_snapshot_dir;

static bool game_allowed() {
    return g_game_budget <= 0 || g_games_played < g_game_budget;
}

// (horizon - wonder_time) / horizon, or 0 when no Wonder finishes.
static double wonder_utility(int seed, const double* x, double horizon, int* town_centers) {
    if (!game_allowed()) return 0;
    try {
        bool legacy = g_game_budget > 0 ? (g_logged_legacy != 0) : true;
        Simulation sim(seed, 0.5, 120, g_match_players, "none", -1, true, legacy, MECH, g_named_map);
        sim.victory_mode = "wonder_race";
        Policy pol = Policy::boom_rule();
        Policy other = Policy::boom_rule();
        other.player = 2;
        apply_search_vector(pol, x);
        apply_search_vector(other, x);
        sim.run_until(horizon, [&](Simulation& s) {
            pol.update(s);
            if (g_match_players >= 2) other.update(s);
        }, true);
        if (town_centers) *town_centers = count_town_centers(sim);
        if (g_game_budget > 0) {
            ++g_games_played;
            if (!g_snapshot_dir.empty()) {
                char name[64];
                std::snprintf(name, sizeof name, "/game_%05d.json", g_games_played);
                set_snapshot_path(g_snapshot_dir + name);
            }
            print_summary(sim);
            write_end_snapshot_if_set(sim);
            std::cout << "trial_game " << g_games_played << "\n" << std::flush;
        }
        double t = sim.players[1].wonder_done_at;
        if (t < 0) return 0;
        return (horizon - t) / horizon;
    } catch (const std::exception& ex) {
        std::cerr << "seed " << seed << " failed " << ex.what() << "\n";
        return 0;
    }
}

static double mean_utility(const int* seeds, int nseeds, const double* x, double horizon) {
    double s = 0;
    for (int i = 0; i < nseeds; ++i) s += wonder_utility(seeds[i], x, horizon, nullptr);
    return s / nseeds;
}

static void copy_vec(double* dst, const double* src) {
    for (int i = 0; i < NCOORD; ++i) dst[i] = src[i];
}

static void run_wonder_hill(const int* seeds, int nseeds, double horizon) {
    double best[NCOORD];
    start_vector(best);
    double best_u = game_allowed() ? mean_utility(seeds, nseeds, best, horizon) : 0;
    PyRandom rng(7100);
    std::cout << "hill start " << best_u << "\n" << std::flush;
    for (int it = 1; it <= 10 && game_allowed(); ++it) {
        for (int c = 0; c < 8 && game_allowed(); ++c) {
            double cand[NCOORD];
            for (int i = 0; i < NCOORD; ++i) {
                double span = BOX_HI[i] - BOX_LO[i];
                cand[i] = clip_coord(i, best[i] + rng.gauss(0.0, 0.12) * span);
            }
            double u = mean_utility(seeds, nseeds, cand, horizon);
            if (u > best_u) {
                best_u = u;
                copy_vec(best, cand);
            }
        }
        std::cout << "hill iter " << it << " utility " << best_u << " extra_tc " << std::lround(best[24]) << "\n" << std::flush;
    }
    if (g_game_budget <= 0) {
        int tc = 0;
        double u = wonder_utility(seeds[0], best, horizon, &tc);
        std::cout << "hill best_utility " << u << " town_centers " << tc << "\n";
    } else {
        std::cout << "hill best_utility " << best_u << "\n";
    }
}

static void run_wonder_cem(const int* seeds, int nseeds, double horizon) {
    double mu[NCOORD], sd[NCOORD];
    start_vector(mu);
    for (int i = 0; i < NCOORD; ++i) sd[i] = 0.25 * (BOX_HI[i] - BOX_LO[i]);
    PyRandom rng(7100);
    std::cout << "cem start " << (game_allowed() ? mean_utility(seeds, nseeds, mu, horizon) : 0) << "\n" << std::flush;
    for (int it = 1; it <= 10 && game_allowed(); ++it) {
        double cands[8][NCOORD];
        double score[8];
        int order[8];
        int played_c = 0;
        for (int c = 0; c < 8 && game_allowed(); ++c) {
            for (int i = 0; i < NCOORD; ++i) cands[c][i] = clip_coord(i, rng.gauss(mu[i], sd[i]));
            score[c] = mean_utility(seeds, nseeds, cands[c], horizon);
            order[c] = c;
            ++played_c;
        }
        if (played_c < 2) break;
        std::sort(order, order + played_c, [&](int a, int b) { return score[a] > score[b]; });
        for (int i = 0; i < NCOORD; ++i) {
            double m = 0;
            for (int e = 0; e < 2; ++e) m += cands[order[e]][i];
            mu[i] = m / 2.0;
            double v = 0;
            for (int e = 0; e < 2; ++e) {
                double d = cands[order[e]][i] - mu[i];
                v += d * d;
            }
            sd[i] = std::max(std::sqrt(v / 2.0), 0.02 * (BOX_HI[i] - BOX_LO[i]));
        }
        std::cout << "cem iter " << it << " elite " << score[order[0]] << " " << score[order[1]]
                  << " extra_tc " << std::lround(mu[24]) << "\n" << std::flush;
    }
}

static bool finite_difference(const int* seeds, int nseeds, const double* theta, double base, double horizon, double* g, double* deltas) {
    for (int i = 0; i < NCOORD; ++i) {
        if (!game_allowed()) {
            g[i] = 0;
            deltas[i] = 1;
            continue;
        }
        double span = BOX_HI[i] - BOX_LO[i];
        deltas[i] = BOX_INT[i] ? std::max(1.0, 0.05 * span) : 0.05 * span;
        double poked[NCOORD];
        copy_vec(poked, theta);
        poked[i] = clip_coord(i, poked[i] + deltas[i]);
        double played = poked[i] - theta[i];
        if (std::fabs(played) < 1e-9) {
            g[i] = 0;
            continue;
        }
        g[i] = (mean_utility(seeds, nseeds, poked, horizon) - base) / played;
    }
    return true;
}

static void ascent(double* theta, const double* g, double step) {
    for (int i = 0; i < NCOORD; ++i) theta[i] = clip_coord(i, theta[i] + step * g[i]);
}

static void restricted_move(double* theta, const double* g) {
    double n2 = 0;
    for (int i = 0; i < NCOORD; ++i) n2 += g[i] * g[i];
    double nrm = std::sqrt(n2);
    double length = std::sqrt(2.0 * 4.5);
    if (nrm < 1e-15) return;
    for (int i = 0; i < NCOORD; ++i) theta[i] = clip_coord(i, theta[i] + length * g[i] / nrm);
}

static bool solve_least_squares(const std::vector<double>& A, int m, int n, const std::vector<double>& dy, double* g) {
    std::vector<double> M(n * n, 0), b(n, 0), aug(n * (n + 1), 0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0;
            for (int r = 0; r < m; ++r) s += A[r * n + i] * A[r * n + j];
            M[i * n + j] = s;
        }
        double s = 0;
        for (int r = 0; r < m; ++r) s += A[r * n + i] * dy[r];
        b[i] = s;
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[i * (n + 1) + j] = M[i * n + j];
        aug[i * (n + 1) + n] = b[i];
    }
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        for (int r = col + 1; r < n; ++r)
            if (std::fabs(aug[r * (n + 1) + col]) > std::fabs(aug[pivot * (n + 1) + col])) pivot = r;
        if (std::fabs(aug[pivot * (n + 1) + col]) < 1e-12) return false;
        if (pivot != col)
            for (int j = col; j <= n; ++j) std::swap(aug[col * (n + 1) + j], aug[pivot * (n + 1) + j]);
        double div = aug[col * (n + 1) + col];
        for (int j = col; j <= n; ++j) aug[col * (n + 1) + j] /= div;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = aug[r * (n + 1) + col];
            for (int j = col; j <= n; ++j) aug[r * (n + 1) + j] -= f * aug[col * (n + 1) + j];
        }
    }
    for (int i = 0; i < n; ++i) g[i] = aug[i * (n + 1) + n];
    return true;
}

static void run_wonder_build(const char* method, const int* seeds, int nseeds, double horizon) {
    double theta[NCOORD];
    start_vector(theta);
    double base = mean_utility(seeds, nseeds, theta, horizon);
    std::cout << method << " start " << base << "\n" << std::flush;
    PyRandom rng(4000);
    for (int step = 0; step < 2; ++step) {
        double g[NCOORD];
        if (std::string(method) == "regression") {
            const int m = NCOORD;
            std::vector<double> A(m * NCOORD), dy(m);
            for (int r = 0; r < m; ++r) {
                if (!game_allowed()) {
                    dy[r] = 0;
                    for (int i = 0; i < NCOORD; ++i) A[r * NCOORD + i] = 0;
                    continue;
                }
                double cand[NCOORD];
                copy_vec(cand, theta);
                for (int i = 0; i < NCOORD; ++i) {
                    double span = BOX_HI[i] - BOX_LO[i];
                    cand[i] = clip_coord(i, cand[i] + rng.gauss(0.0, 0.12 * span));
                    A[r * NCOORD + i] = cand[i] - theta[i];
                }
                dy[r] = mean_utility(seeds, nseeds, cand, horizon) - base;
            }
            if (!solve_least_squares(A, m, NCOORD, dy, g)) {
                std::cout << method << " step " << (step + 1) << " singular\n" << std::flush;
                continue;
            }
            ascent(theta, g, 10.0);
        } else {
            double deltas[NCOORD];
            finite_difference(seeds, nseeds, theta, base, horizon, g, deltas);
            if (std::string(method) == "restricted") restricted_move(theta, g);
            else ascent(theta, g, 10.0);
        }
        if (!game_allowed()) break;
        base = mean_utility(seeds, nseeds, theta, horizon);
        std::cout << method << " step " << (step + 1) << " utility " << base
                  << " extra_tc " << std::lround(theta[24]) << "\n" << std::flush;
    }
    if (g_game_budget <= 0) {
        int tc = 0;
        double u = wonder_utility(seeds[0], theta, horizon, &tc);
        std::cout << method << " final_utility " << u << " town_centers " << tc << "\n" << std::flush;
    }
}

// ---------------------------------------------------------------------------
// Multi-map search with train/test splits (added 15 Nov 2026).
//
// A task is (map, seed). "gen" is the seed generator; any other name is a named map
// from named_map_cache.json. Every split puts each map class (gen, land, water,
// mixed, nomad) in both train and test. Searches fit on the train tasks only, and the
// final vector is then played on the test tasks, which the search never saw.
//
// Fitness of one game (horizon H):
//   Wonder finished at t:  F = 1 + (H - t) / H          (in (1, 2])
//   otherwise:             F = 0.999 * (ages_done + frac) / 4   (in [0, 1))
// frac is progress toward the next step: the fraction of the next age's food/gold
// cost in stock, or in Imperial, half the Wonder's wood/gold/stone in stock plus half
// the Wonder's construction progress. So a finished Wonder always beats an unfinished
// one, Wonder time is the objective among finished games, and the progress term only
// separates games that never finish (most named maps with the start vector).
// ---------------------------------------------------------------------------
struct Task {
    std::string map;  // "gen" or a named-map key
    int seed;
    std::string civ = "generic";
    bool explicit_civ = false;
};

struct GameOut {
    double fitness = 0, wonder = -1, feudal = -1, castle = -1, imperial = -1;
    double tc_idle_at_feudal = -1, wonder_progress = 0, wall = 0;
    double gathered[4] = {0, 0, 0, 0};
    std::string age = "dark";
    std::map<std::string, std::array<long, 2>> commands;
    std::map<std::string, long> rejects, probes;  // "key|reason" counts (v5)
    double end_time = 0;
    std::string final_json, snaps_json, extra_json;  // v5: snapshot at the end, timeline, landing log
    std::string transport_json;
    int decisions = 0, disagree = 0;                   // v5: macro decisions, and ones where ac != prior
    PriorOverrideCounts checklist;                     // departures from the hand-written checklist (prior_override.hpp)
    bool failed = false;
};
static bool g_keep_snaps = false;  // v5: keep snapshots in GameOut even without a dataset file
static bool g_trace_landings = false;
static int g_landing_rule = 1;     // v5: Policy::landing_rule for every game (0 = v4 rule)
static double g_ac_lr = 0.03;      // v5: actor learning rate (critic 0.05, beta 0.03 unchanged)

// Dataset log: one JSON line per game with snapshots every g_snap_every seconds.
static std::ofstream* g_dataset = nullptr;
static std::mutex g_dataset_mu;
static std::string g_tag;
static double g_snap_every = 600;

// A caller can only capture one distinct state at each sampling opportunity.
static bool snapshot_due(double time, double& next) {
    constexpr double tolerance = 1e-9;
    if (time + tolerance < next) return false;
    next += g_snap_every;
    if (next <= time + tolerance) next = time + g_snap_every;
    return true;
}
static std::string g_init_path;
// Local step sizes in unit-box coordinates (fraction of each coordinate's range). The first
// v3 runs used 0.12 / 0.25 / 0.1 / 0.15: with 103 coordinates every candidate was worse than
// the start vector, so no method moved. 15 Nov 2026.
static double g_step = 0.04;  // transfer: start the search here instead of the start vector
// legacy_gather_reach for transfer/playtasks games. true reproduces the saved Python runs
// (villagers can stall off-centre and be re-tasked every tick); false is the fixed engine.
static bool g_play_legacy = true;
static std::string g_agg = "mean";
// Search objective for the parameter searches (transfer --objective):
//   wonders  (default) Wonder Race outcomes: Wonders finished within the horizon first, then
//            a faster median Wonder time with unfinished games counted at the horizon, then
//            a faster mean on the same terms (exactly lexicographic; ages play no part).
//   fitness  the old fitness score averaged over the training tasks; only with
//            --legacy-fitness, which is also its default there.
static std::string g_objective;  // empty: the default for the scoring mode
static const std::string& search_objective() {
    static const std::string wonders = "wonders", fitness = "fitness";
    if (!g_objective.empty()) return g_objective;
    return aoe::scoring::legacy_fitness() ? fitness : wonders;
}
static double g_objective_horizon = 7200;

static int age_stage(const std::string& a) { return a == "dark" ? 0 : a == "feudal" ? 1 : a == "castle" ? 2 : 3; }

static void snapshot_json(std::ostream& o, Simulation& s) {
    const Player& p = s.players[1];
    int nv = 0;
    double walked = 0, idle = 0, crowd = 0, crowd_wait_total = 0;
    for (int id : s.villagers.order)
        if (const Villager* v = s.villagers.get(id); v && v->owner == 1) {
            ++nv;
            walked += v->walked;
            idle += v->idle_seconds;
            crowd += v->crowd_seconds;
            crowd_wait_total += v->stuck_seconds;
        }
    std::map<std::string, int> blds;
    for (int id : s.world.buildings.order) {
        const Building* b = s.world.buildings.get(id);
        if (b && b->owner == 1 && b->complete()) ++blds[b->kind];
    }
    std::vector<std::string> techs(p.techs.begin(), p.techs.end());
    std::sort(techs.begin(), techs.end());
    o << "{\"t\":" << s.time << ",\"villagers\":" << nv << ",\"pop\":" << s.population(1) << ",\"pop_cap\":" << s.pop_cap(1)
      << ",\"age\":" << age_stage(p.age) << ",\"gathered\":[" << p.gathered[0] << "," << p.gathered[1] << "," << p.gathered[2] << ","
      << p.gathered[3] << "],\"stock\":[" << p.stock[0] << "," << p.stock[1] << "," << p.stock[2] << "," << p.stock[3]
      << "],\"walked_per_villager\":" << (nv ? walked / nv : 0) << ",\"idle_per_villager\":" << (nv ? idle / nv : 0)
      << ",\"crowd_per_villager\":" << (nv ? crowd / nv : 0) << ",\"stuck_per_villager\":" << (nv ? crowd_wait_total / nv : 0)
      << ",\"explored\":" << p.fog.explored_fraction() << ",\"tc_idle\":" << p.tc_idle_seconds
      << ",\"pop_capped\":" << p.pop_capped_seconds << ",\"buildings\":{";
    bool first = true;
    for (auto& [k, n] : blds) {
        o << (first ? "" : ",") << "\"" << k << "\":" << n;
        first = false;
    }
    o << "},\"techs\":[";
    for (size_t i = 0; i < techs.size(); ++i) o << (i ? "," : "") << "\"" << techs[i] << "\"";
    o << "]";
    // v5: what the villagers are doing (food, wood, gold, stone, build, idle, other), the
    // Wonder's progress and builders, and the resources left in nodes the player knows.
    auto group = [](const std::string& k) { return k == "wood" ? 1 : k == "gold" ? 2 : k == "stone" ? 3 : 0; };
    int wk[7] = {0, 0, 0, 0, 0, 0, 0};
    int wonder_id = -1;
    double wonder_prog = 0;
    for (int id : s.world.buildings.order) {
        const Building* b = s.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "wonder" && b->progress >= wonder_prog) {
            wonder_id = b->id;
            wonder_prog = b->progress;
        }
    }
    int wonder_builders = 0;
    for (int id : s.villagers.order) {
        const Villager* v = s.villagers.get(id);
        if (!v || v->owner != 1) continue;
        if (v->mode == VMode::WalkResource || v->mode == VMode::Gather) {
            const ResourceNode* n = s.world.resources.get(v->target_id);
            ++wk[n ? group(n->kind) : 6];
        } else if (v->mode == VMode::Return) {
            ++wk[static_cast<int>(v->carried_kind)];
        } else if (v->mode == VMode::WalkBuild || v->mode == VMode::Build) {
            ++wk[4];
            if (wonder_id >= 0 && v->target_id == wonder_id) ++wonder_builders;
        } else if (v->mode == VMode::Idle) {
            ++wk[5];
        } else {
            ++wk[6];
        }
    }
    double left[4] = {0, 0, 0, 0};
    for (int id : p.known.order) {
        const KnownNode* k = p.known.get(id);
        if (!k) continue;
        const ResourceNode* n = s.world.resources.get(k->id);
        if (!n || !(n->amount > 0) || n->kind == "farm" || n->kind == "fish") continue;
        left[group(n->kind)] += n->amount;
    }
    o << ",\"workers\":[" << wk[0] << "," << wk[1] << "," << wk[2] << "," << wk[3] << "," << wk[4] << "," << wk[5] << "," << wk[6]
      << "],\"wonder\":" << wonder_prog << ",\"wonder_builders\":" << wonder_builders << ",\"known_left\":[" << left[0] << "," << left[1]
      << "," << left[2] << "," << left[3] << "]}";
}

static void counts_json(std::ostream& o, const std::map<std::string, long>& c) {
    o << "{";
    bool first = true;
    for (auto& [k, v] : c) {
        o << (first ? "" : ",") << "\"" << k << "\":" << v;
        first = false;
    }
    o << "}";
}

static void commands_json(std::ostream& o, const std::map<std::string, std::array<long, 2>>& c) {
    o << "{";
    bool first = true;
    for (auto& [k, v] : c) {
        o << (first ? "" : ",") << "\"" << k << "\":[" << v[0] << "," << v[1] << "]";
        first = false;
    }
    o << "}";
}

static const char* map_class(const std::string& m_in) {
    const std::string m = named_base_key(m_in);
    static const char* land[] = {"salt_marsh", "alpine_lakes", "socotra", "border_dispute", "chaos_pit", "enclosed", "crater"};
    static const char* water[] = {"migration", "pacific_islands", "bog_islands", "crater_lake", "shipwreck"};
    static const char* nomad[] = {"pilgrims", "nomad", "mired", "graupel", "water_nomad"};
    static const char* mixed[] = {"city_of_lakes", "dorothea_quarry", "volcanic_island"};
    if (m == "gen") return "gen";
    for (auto k : land) if (m == k) return "land";
    for (auto k : water) if (m == k) return "water";
    for (auto k : nomad) if (m == k) return "nomad";
    for (auto k : mixed) if (m == k) return "mixed";
    return "?";
}

static const char* ALL_NAMED[] = {"pilgrims", "migration", "pacific_islands", "bog_islands", "salt_marsh",
                                  "nomad", "city_of_lakes", "alpine_lakes", "crater_lake", "socotra",
                                  "border_dispute", "chaos_pit", "mired", "enclosed", "shipwreck",
                                  "dorothea_quarry", "crater", "volcanic_island", "graupel", "water_nomad"};

// Fold A and fold B use disjoint training maps. Each fold trains on 2 land, 1 water,
// 1 nomad, 1 mixed and 2 generator seeds, and tests on everything else.
// Random civ assignment draws from the first 8 (rng() % 8, unchanged since v4); the per-civ
// evaluation covers all 10. Huns and Khmer added 16 Nov 2026 (v6).
static const char* CIVS[] = {"generic", "britons", "franks", "mongols", "chinese", "celts", "goths", "aztecs", "huns", "khmer"};

// "rand:K": stratified random split with seed K. From each class, train takes
// land 2, water 1, nomad 1, mixed 1, gen 2 (of seeds 7000-7004); test is the rest.
// Maps whose games take over ~40 s each; they stay in test but are not drawn for training.
static const char* SLOW_MAPS[] = {"salt_marsh", "chaos_pit", "crater_lake", "pacific_islands", "nomad", "water_nomad", "city_of_lakes"};
static bool g_train_exclude_slow = true;

static std::vector<Task> random_split(unsigned k, bool train) {
    std::mt19937 rng(k * 2654435761u + 17u);
    std::map<std::string, std::vector<std::string>> pools;
    for (auto m : ALL_NAMED) pools[map_class(m)].push_back(m);
    std::map<std::string, int> take{{"land", 1}, {"water", 1}, {"nomad", 1}, {"mixed", 1}};
    std::vector<Task> tr, te;
    for (auto& [cls, maps] : pools) {
        std::shuffle(maps.begin(), maps.end(), rng);
        int taken = 0;
        for (auto& m : maps) {
            bool slow = std::find_if(std::begin(SLOW_MAPS), std::end(SLOW_MAPS), [&](const char* s) { return m == s; }) != std::end(SLOW_MAPS);
            if (taken < take[cls] && !(slow && g_train_exclude_slow)) {
                tr.push_back({m, 7000});
                ++taken;
            } else {
                te.push_back({m, 7000});
            }
        }
    }
    std::vector<int> gen{7000, 7001, 7002, 7003, 7004};
    std::shuffle(gen.begin(), gen.end(), rng);
    for (size_t i = 0; i < gen.size(); ++i) (i < 2 ? tr : te).push_back({"gen", gen[i]});
    return train ? tr : te;
}

static std::vector<Task> split_tasks(const std::string& split, bool train) {
    if (split.rfind("rand:", 0) == 0) return random_split(static_cast<unsigned>(std::stoul(split.substr(5))), train);
    std::vector<std::string> tr_named;
    std::vector<int> tr_gen, te_gen;
    if (split == "A") {
        tr_named = {"enclosed", "border_dispute", "migration", "pilgrims", "dorothea_quarry"};
        tr_gen = {7000, 7001};
        te_gen = {7002, 7003, 7004};
    } else if (split == "B") {
        tr_named = {"crater", "socotra", "bog_islands", "graupel", "volcanic_island"};
        tr_gen = {7002, 7003};
        te_gen = {7000, 7001, 7004};
    } else if (split == "all") {
        tr_gen = {};
        te_gen = {7000, 7001, 7002, 7003, 7004};
        for (auto m : ALL_NAMED) tr_named.push_back(m);
        if (train) {
            std::vector<Task> t;
            for (auto& m : tr_named) t.push_back({m, 7000});
            for (int s : te_gen) t.push_back({"gen", s});
            return t;
        }
    } else {
        throw std::runtime_error("split must be A, B, all or rand:K");
    }
    std::vector<Task> t;
    if (train) {
        for (auto& m : tr_named) t.push_back({m, 7000});
        for (int s : tr_gen) t.push_back({"gen", s});
    } else {
        for (auto m : ALL_NAMED)
            if (std::find(tr_named.begin(), tr_named.end(), m) == tr_named.end()) t.push_back({m, 7000});
        for (int s : te_gen) t.push_back({"gen", s});
    }
    return t;
}

// "map@seed,map@seed"; map "gen" is the seed generator.
static std::vector<Task> parse_tasks(const std::string& spec) {
    std::vector<Task> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        // "map@seed" or "map@seed:civ" (v5)
        std::string civ = "generic";
        auto colon = item.find(':');
        if (colon != std::string::npos) {
            civ = item.substr(colon + 1);
            item = item.substr(0, colon);
        }
        auto at = item.find('@');
        Task t{item.substr(0, at), at == std::string::npos ? 7000 : std::stoi(item.substr(at + 1)),
               civ, colon != std::string::npos && !civ.empty()};
        if (t.map != "gen" && !named_map_key(t.map)) throw std::runtime_error("unknown map " + t.map);
        out.push_back(t);
    }
    return out;
}

// Fills g from a finished game and appends the dataset line (shared by vector and macro games).
static void score_and_log(const Task& task, const double* x, Simulation& sim, double horizon, GameOut& g, const std::string& snaps_str,
                          const std::string& algo) {
    const Player& p = sim.players[1];
    g.commands = sim.commands;
    g.rejects = sim.rejects;
    g.probes = sim.probes;
    g.end_time = sim.time;
    if (sim.trace_landings) {
        std::ostringstream out;
        out << std::setprecision(10) << "{\"first_wood_delivery_seconds\":";
        if (sim.first_wood_delivery[1] < 0) out << "null";
        else out << sim.first_wood_delivery[1];
        out << ",\"passenger_landings\":[";
        const auto land = sim.landing_trace.empty() ? std::vector<int>{} : sim.world.terrain_land_components();
        const auto component_at = [&](Point pos) {
            Point tile = tile_of(pos);
            const int x = static_cast<int>(tile.x), y = static_cast<int>(tile.y);
            return sim.world.in_bounds_xy(x, y) ? land[y * sim.world.width + x] : -1;
        };
        bool first = true;
        for (const auto& landing : sim.landing_trace) {
            out << (first ? "" : ",") << "{\"seconds\":" << landing.time
                << ",\"ship_id\":" << landing.ship << ",\"passenger_id\":" << landing.passenger
                << ",\"player\":" << landing.player << ",\"kind\":\"" << landing.kind
                << "\",\"from\":[" << landing.from.x << "," << landing.from.y
                << "],\"to\":[" << landing.to.x << "," << landing.to.y
                << "],\"crossed_land_components\":";
            const int from = component_at(landing.from), to = component_at(landing.to);
            if (from < 0 || to < 0) out << "null";
            else out << (from != to ? "true" : "false");
            out << ",\"first_deposit_after_landing_seconds\":";
            if (landing.first_deposit < 0) out << "null";
            else out << landing.first_deposit;
            out << "}";
            first = false;
        }
        out << "]}";
        g.transport_json = out.str();
    }
    if (g_keep_snaps) {
        std::ostringstream fs;
        fs << std::setprecision(8);
        snapshot_json(fs, sim);
        g.final_json = fs.str();
        g.snaps_json = snaps_str;
    }
    g.feudal = age_time(sim, "research_completed", "feudal_age");
    g.castle = age_time(sim, "research_completed", "castle_age");
    g.imperial = age_time(sim, "research_completed", "imperial_age");
    g.wonder = p.wonder_done_at;
    g.age = p.age;
    for (int r = 0; r < 4; ++r) g.gathered[r] = p.gathered[r];
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "wonder") g.wonder_progress = std::max(g.wonder_progress, b->progress);
    }
    if (g.wonder >= 0) {
        g.fitness = 1.0 + (horizon - g.wonder) / horizon;
    } else {
        int stage = age_stage(p.age);
        auto have = [&](Resource r, double need) { return std::min(p.stock[(int)r], need); };
        double frac;
        if (stage == 0) frac = have(Resource::Food, 500) / 500.0;
        else if (stage == 1) frac = (have(Resource::Food, 800) + have(Resource::Gold, 200)) / 1000.0;
        else if (stage == 2) frac = (have(Resource::Food, 1000) + have(Resource::Gold, 800)) / 1800.0;
        else frac = 0.5 * (have(Resource::Wood, 1000) + have(Resource::Gold, 1000) + have(Resource::Stone, 1000)) / 3000.0 +
            0.5 * g.wonder_progress;
        g.fitness = 0.999 * (stage + frac) / 4.0;
    }
    if (g_dataset) {
        std::ostringstream line;
        line << std::setprecision(10) << "{\"tag\":\"" << g_tag << "\",\"map\":\"" << task.map << "\",\"class\":\"" << map_class(task.map)
         << "\",\"seed\":" << task.seed << ",\"civ\":\"" << task.civ << "\",\"horizon\":" << horizon << ",\"feudal\":" << g.feudal
         << ",\"castle\":" << g.castle << ",\"imperial\":" << g.imperial << ",\"wonder\":" << g.wonder << ",\"end_time\":" << g.end_time;
        if (aoe::scoring::legacy_fitness()) line << ",\"fitness\":" << g.fitness;
        line << ",\"algo\":\"" << algo << "\",\"vector\":[";
        for (int i = 0; i < NCOORD; ++i) line << (i ? "," : "") << x[i];
        line << "],\"commands\":";
        commands_json(line, g.commands);
        line << ",\"rejects\":";
        counts_json(line, g.rejects);
        line << ",\"probes\":";
        counts_json(line, g.probes);
        line << ",\"final\":";
        snapshot_json(line, sim);
        line << ",\"snaps\":[" << snaps_str << "]}\n";
        std::lock_guard<std::mutex> lk(g_dataset_mu);
        *g_dataset << line.str() << std::flush;
    }
}

// v12 (17 Nov 2026), HRL-lite options: a vector line may carry 3 x 31 extra numbers, the micro (villager-behaviour)
// parameters for Feudal, Castle and Imperial. The base vector holds Dark Age micro; at each age-up the policy's micro
// parameters switch to that age's set (macro parameters stay). Keyed by the candidate's data pointer.
static const int PHASE_MICRO_IDX[31] = {6, 7, 19, 20, 35, 36, 37, 38, 39, 40, 41, 42, 44, 54, 55, 56, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 94, 95, 96, 97};
static std::unordered_map<const double*, std::vector<double>> g_phase_micro;

static GameOut play_task(const Task& task, const double* x, double horizon) {
    GameOut g;
    auto t0 = std::chrono::steady_clock::now();
    if (!ledger::start_game(horizon)) {
        g.failed = true;
        std::cerr << task.map << "@" << task.seed << " refused: train game budget exhausted\n";
        return g;
    }
    try {
        default_civ() = task.civ;
        Simulation sim(task.seed, 0.5, 120, 1, "none", -1, true, g_play_legacy, MECH, task.map == "gen" ? "" : task.map);
        sim.victory_mode = "wonder_race";
        sim.trace_landings = g_trace_landings;
        Policy pol = Policy::boom_rule();
        apply_search_vector(pol, x);
        pol.landing_rule = g_landing_rule;
        std::ostringstream snaps;
        snaps << std::setprecision(8);
        double next_snap = g_snap_every;
        int nsnap = 0;
        double tc_placed = -1, tc_done = -1;
        auto pm = g_phase_micro.find(x);
        std::string micro_age = "dark";
        sim.run_until(horizon, [&](Simulation& s) {
            if (pm != g_phase_micro.end() && s.players[1].age != micro_age) {
                micro_age = s.players[1].age;
                int ph = micro_age == "feudal" ? 0 : micro_age == "castle" ? 1 : micro_age == "imperial" ? 2 : -1;
                if (ph >= 0) {
                    std::array<double, NCOORD> y;
                    for (int i = 0; i < NCOORD; ++i) y[i] = x[i];
                    for (int k = 0; k < 31; ++k) y[PHASE_MICRO_IDX[k]] = clip_coord(PHASE_MICRO_IDX[k], pm->second[ph * 31 + k]);
                    apply_search_vector(pol, y.data());
                    pol.landing_rule = g_landing_rule;
                }
            }
            pol.update(s);
            if (g.tc_idle_at_feudal < 0 && s.players[1].age != "dark") g.tc_idle_at_feudal = s.players[1].tc_idle_seconds;
            if (tc_done < 0) {
                for (int id : s.world.buildings.order) {
                    const Building* b = s.world.buildings.get(id);
                    if (!b || b->owner != 1 || b->kind != "town_center") continue;
                    if (tc_placed < 0) tc_placed = s.time;
                    if (b->complete()) tc_done = s.time;
                }
            }
            if ((g_dataset || g_keep_snaps) && snapshot_due(s.time, next_snap)) {
                if (nsnap++) snaps << ",";
                snapshot_json(snaps, s);
            }
        }, true);
        score_and_log(task, x, sim, horizon, g, snaps.str(), "vector");
        std::ostringstream ex;
        ex << std::setprecision(8) << "{\"tc_placed\":" << tc_placed << ",\"tc_done\":" << tc_done << ",\"landings\":[";
        for (size_t i = 0; i < pol.landing_log.size(); ++i) {
            const auto& l = pol.landing_log[i];
            ex << (i ? "," : "") << "{\"kind\":" << l.kind << ",\"t\":" << l.t << ",\"candidates\":" << l.candidates << ",\"sampled\":" << l.sampled << ",\"passed\":" << l.passed
               << ",\"trees\":" << l.trees << ",\"gold\":" << l.gold << ",\"stone\":" << l.stone << ",\"food\":" << l.food
               << ",\"site\":" << (l.site ? "true" : "false") << ",\"dist\":" << l.dist << "}";
        }
        ex << "],\"unloads\":" << pol.first_tc_landings << "}";
        g.extra_json = ex.str();
    } catch (const std::exception& ex) {
        g.failed = true;
        std::cerr << task.map << "@" << task.seed << " failed " << ex.what() << "\n";
    }
    g.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return g;
}

using Vec = std::array<double, NCOORD>;
static int g_threads = 8;

// Plays every (candidate, task) pair on g_threads threads. out[c][t].
static std::vector<std::vector<GameOut>> eval_batch(const std::vector<Vec>& cands, const std::vector<Task>& tasks, double horizon) {
    std::vector<std::vector<GameOut>> out(cands.size(), std::vector<GameOut>(tasks.size()));
    size_t n = cands.size() * tasks.size();
    std::atomic<size_t> next{0};
    auto worker = [&] {
        for (;;) {
            size_t k = next.fetch_add(1);
            if (k >= n) return;
            size_t c = k / tasks.size(), t = k % tasks.size();
            out[c][t] = play_task(tasks[t], cands[c].data(), horizon);
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < std::max(1, g_threads); ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    return out;
}

static double plain_mean(const std::vector<GameOut>& row) {
    double s = 0;
    for (auto& g : row) s += g.fitness;
    return row.empty() ? 0 : s / row.size();
}

// Training aggregate over tasks: "mean", or "cvar25" = 0.5 * mean + 0.5 * mean of the worst
// quarter of tasks (at least one), which rewards vectors that hold up on every map.
// One number that orders candidates exactly as the Wonder Race rule does, lexicographically:
// more Wonders finished within the horizon H, then a faster censored median Wonder time
// (a game with no Wonder counts as H), then a faster censored mean. CEM, hill climbing and
// ES only compare these numbers; SPSA and REINFORCE also need differences, hence a scalar.
//   score = wonders + 0.5 * (1 - median / H) + 5e-7 * (1 - mean / H)
// The median term lies in [0, 0.5], so it never outweighs one Wonder. Game times are
// multiples of the tick, so two different medians differ by at least half a tick, which
// moves the median term by at least 0.25 * tick / H; the whole mean term is at most 5e-7.
// So the order is exactly lexicographic whenever tick > 2e-6 * H (0.0144 s at H = 7,200 s;
// the Wonder Race tick is 0.5 s). Ages reached play no part.
static double wonder_objective(const std::vector<GameOut>& row) {
    if (row.empty()) return 0;
    const double H = g_objective_horizon;
    std::vector<double> t;
    int wonders = 0;
    for (auto& g : row) {
        const bool done = !g.failed && g.wonder >= 0 && g.wonder <= H;
        wonders += done;
        t.push_back(done ? g.wonder : H);
    }
    std::vector<double> sorted = t;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    const double median = n % 2 ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    const double mean = std::accumulate(t.begin(), t.end(), 0.0) / n;
    return wonders + 0.5 * (1.0 - median / H) + 5e-7 * (1.0 - mean / H);
}

static double mean_fit(const std::vector<GameOut>& row) {
    if (search_objective() == "wonders") return wonder_objective(row);
    if (g_agg != "cvar25" || row.empty()) return plain_mean(row);
    std::vector<double> f;
    for (auto& g : row) f.push_back(g.fitness);
    std::sort(f.begin(), f.end());
    size_t k = std::max<size_t>(1, f.size() / 4);
    double w = 0;
    for (size_t i = 0; i < k; ++i) w += f[i];
    return 0.5 * plain_mean(row) + 0.5 * w / k;
}

// Micro coordinates: villager- and scout-level control (hunting, luring, herding,
// fleeing, scouting, per-node crowding, idle re-tasking, builder choice). Macro is
// everything else (build order, villager counts, age timing, economy split, market,
// camps, Wonder staffing). Indices follow experiments.SEARCH_SPACE.
static const int MICRO_IDX[] = {6, 7, 19, 20, 35, 36, 37, 38, 39, 40, 41, 42, 44, 54, 55, 56,
                                81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 94, 95, 96, 97};

static std::vector<int> coord_set(const std::string& which) {
    std::vector<int> micro(std::begin(MICRO_IDX), std::end(MICRO_IDX)), out;
    for (int i = 0; i < NCOORD; ++i) {
        bool is_micro = std::find(micro.begin(), micro.end(), i) != micro.end();
        if (which == "all" || (which == "micro" && is_micro) || (which == "macro" && !is_micro)) out.push_back(i);
    }
    if (out.empty()) throw std::runtime_error("coords must be all, micro or macro");
    return out;
}

// Unit-cube helpers: search methods work in u in [0,1] on the active coordinates.
static double to_unit(int i, double x) { return (x - BOX_LO[i]) / (BOX_HI[i] - BOX_LO[i]); }
static double from_unit(int i, double u) { return clip_coord(i, BOX_LO[i] + std::min(1.0, std::max(0.0, u)) * (BOX_HI[i] - BOX_LO[i])); }

struct SearchLog {
    Vec best;
    double best_fit = -1;
    int candidates = 0;
    std::vector<double> curve;  // best-so-far train fitness after each batch
};

struct TrainingMatchFailure : std::runtime_error {
    size_t candidate;
    std::vector<GameOut> games;

    TrainingMatchFailure(size_t index, const std::vector<GameOut>& results)
        : std::runtime_error("training batch contains failed matches"), candidate(index), games(results) {}
};

static bool has_failed_matches(const std::vector<GameOut>& games) {
    return std::any_of(games.begin(), games.end(), [](const GameOut& game) { return game.failed; });
}

static void consider(SearchLog& log, const std::vector<Vec>& cands, const std::vector<std::vector<GameOut>>& res, std::vector<double>* fits = nullptr) {
    for (size_t c = 0; c < res.size(); ++c)
        if (has_failed_matches(res[c])) throw TrainingMatchFailure(c, res[c]);
    for (size_t c = 0; c < cands.size(); ++c) {
        double f = mean_fit(res[c]);
        if (fits) fits->push_back(f);
        if (f > log.best_fit) {
            log.best_fit = f;
            log.best = cands[c];
        }
    }
    log.candidates += static_cast<int>(cands.size());
    log.curve.push_back(log.best_fit);
}

// Logarithmic rank utilities from Algorithms for Decision Making, Eq. (10.13).
// Give tied candidates the same average utility to avoid a gradient from input order.
static std::vector<double> es_rank_weights(const std::vector<double>& fitness) {
    const size_t population = fitness.size();
    std::vector<size_t> order(population);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fitness[a] > fitness[b]; });
    const double cutoff = std::log(population / 2.0 + 1.0);
    std::vector<double> by_rank(population), weights(population);
    for (size_t i = 0; i < population; ++i) by_rank[i] = std::max(0.0, cutoff - std::log(i + 1.0));
    const double total = std::accumulate(by_rank.begin(), by_rank.end(), 0.0);
    for (size_t i = 0; i < population;) {
        size_t end = i + 1;
        while (end < population && fitness[order[end]] == fitness[order[i]]) ++end;
        const double sum = std::accumulate(by_rank.begin() + i, by_rank.begin() + end, 0.0);
        const double weight = sum / (total * (end - i)) - 1.0 / population;
        for (; i < end; ++i) weights[order[i]] = weight;
    }
    return weights;
}

static Vec search_start_vector() {
    Vec start;
    start_vector(start.data());
    if (!g_init_path.empty() && !read_vector_file(g_init_path, start.data())) throw std::runtime_error("cannot read " + g_init_path);
    return start;
}

// Methods (budget = number of candidate vectors; each is played on every train task):
//   random     uniform samples in the box
//   hill       (1+8) evolution: 8 Gaussian moves around the incumbent, keep the best
//   cem        cross-entropy: population 8, elite 2, refit mean and sd
//   spsa       4 antithetic pairs per step, averaged simultaneous-perturbation gradient
//   reinforce  Gaussian search distribution over parameters, REINFORCE (score-function)
//              gradient on its mean and log-sd with a mean baseline; this is the
//              policy-gradient method in parameter space (PGPE/NES family)
//   es         rank-shaped diagonal Gaussian evolution strategies with separate
//              learned scales per coordinate, starting from CEM's distribution
static SearchLog run_multimap(const std::string& method, const std::vector<int>& active, const std::vector<Task>& train,
                              double horizon, int budget, unsigned rng_seed, const Vec& start) {
    if (method == "es" && (!std::isfinite(2.0 * g_step) || g_step <= 0.0))
        throw std::runtime_error("es requires a finite positive --step");
    SearchLog log;
    {
        std::vector<Vec> c{start};
        consider(log, c, eval_batch(c, train, horizon));
        log.candidates = 0;  // the start vector is not charged to the budget
    }
    PyRandom rng(rng_seed);
    const int n = static_cast<int>(active.size());
    auto make = [&](const std::vector<double>& u) {
        Vec x = start;
        for (int k = 0; k < n; ++k) x[active[k]] = from_unit(active[k], u[k]);
        return x;
    };
    std::vector<double> u0(n);
    for (int k = 0; k < n; ++k) u0[k] = to_unit(active[k], start[active[k]]);
    const int B = 8;
    if (method == "random") {
        while (log.candidates < budget) {
            std::vector<Vec> cands;
            for (int c = 0; c < B; ++c) {
                std::vector<double> u(n);
                for (auto& v : u) v = rng.uniform(0, 1);
                cands.push_back(make(u));
            }
            consider(log, cands, eval_batch(cands, train, horizon));
        }
    } else if (method == "hill") {
        std::vector<double> inc = u0;
        double inc_f = log.best_fit;
        while (log.candidates < budget) {
            std::vector<Vec> cands;
            std::vector<std::vector<double>> us;
            for (int c = 0; c < B; ++c) {
                std::vector<double> u = inc;
                for (auto& v : u) v = std::min(1.0, std::max(0.0, v + rng.gauss(0.0, g_step)));
                us.push_back(u);
                cands.push_back(make(u));
            }
            std::vector<double> fits;
            consider(log, cands, eval_batch(cands, train, horizon), &fits);
            for (int c = 0; c < B; ++c)
                if (fits[c] > inc_f) {
                    inc_f = fits[c];
                    inc = us[c];
                }
        }
    } else if (method == "cem") {
        std::vector<double> mu = u0, sd(n, 2.0 * g_step);
        while (log.candidates < budget) {
            std::vector<Vec> cands;
            std::vector<std::vector<double>> us;
            for (int c = 0; c < B; ++c) {
                std::vector<double> u(n);
                for (int k = 0; k < n; ++k) u[k] = std::min(1.0, std::max(0.0, rng.gauss(mu[k], sd[k])));
                us.push_back(u);
                cands.push_back(make(u));
            }
            std::vector<double> fits;
            consider(log, cands, eval_batch(cands, train, horizon), &fits);
            std::vector<int> ord(B);
            for (int c = 0; c < B; ++c) ord[c] = c;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return fits[a] > fits[b]; });
            for (int k = 0; k < n; ++k) {
                double m = (us[ord[0]][k] + us[ord[1]][k]) / 2.0;
                double v = ((us[ord[0]][k] - m) * (us[ord[0]][k] - m) + (us[ord[1]][k] - m) * (us[ord[1]][k] - m)) / 2.0;
                mu[k] = m;
                sd[k] = std::max(std::sqrt(v), 0.25 * g_step);
            }
        }
    } else if (method == "spsa") {
        std::vector<double> th = u0;
        int step = 0;
        while (log.candidates < budget) {
            ++step;
            double c_k = g_step / std::pow(step, 0.101), a_k = 3.0 * g_step / std::pow(step, 0.602);
            std::vector<std::vector<double>> deltas;
            std::vector<Vec> cands;
            for (int pr = 0; pr < B / 2; ++pr) {
                std::vector<double> d(n), up(n), dn(n);
                for (int k = 0; k < n; ++k) {
                    d[k] = rng.uniform(0, 1) < 0.5 ? -1.0 : 1.0;
                    up[k] = th[k] + c_k * d[k];
                    dn[k] = th[k] - c_k * d[k];
                }
                deltas.push_back(d);
                cands.push_back(make(up));
                cands.push_back(make(dn));
            }
            std::vector<double> fits;
            consider(log, cands, eval_batch(cands, train, horizon), &fits);
            for (int k = 0; k < n; ++k) {
                double g = 0;
                for (int pr = 0; pr < B / 2; ++pr) g += (fits[2 * pr] - fits[2 * pr + 1]) / (2.0 * c_k * deltas[pr][k]);
                g /= (B / 2);
                th[k] = std::min(1.0, std::max(0.0, th[k] + a_k * g));
            }
        }
    } else if (method == "reinforce" || method == "es") {
        const bool rank_shaped = method == "es";
        const double initial_sd = (rank_shaped ? 2.0 : 1.25) * g_step;
        std::vector<double> mu = u0, logsd(n, std::log(initial_sd));
        const double lr_mu = 0.2, lr_sd = 0.1;
        while (log.candidates < budget) {
            std::vector<double> sd(n);
            for (int k = 0; k < n; ++k)
                sd[k] = rank_shaped && log.candidates == 0 ? initial_sd : std::exp(logsd[k]);
            std::vector<std::vector<double>> eps;
            std::vector<Vec> cands;
            for (int c = 0; c < B; ++c) {
                std::vector<double> e(n), u(n);
                for (int k = 0; k < n; ++k) {
                    e[k] = rng.gauss(0.0, 1.0);
                    u[k] = mu[k] + sd[k] * e[k];
                }
                eps.push_back(e);
                cands.push_back(make(u));
            }
            std::vector<double> fits;
            consider(log, cands, eval_batch(cands, train, horizon), &fits);
            std::vector<double> weights;
            if (rank_shaped) {
                weights = es_rank_weights(fits);
            } else {
                double mean = 0, var = 0;
                for (double f : fits) mean += f;
                mean /= B;
                for (double f : fits) var += (f - mean) * (f - mean);
                double sdv = std::sqrt(var / B);
                if (sdv < 1e-12) continue;
                for (double f : fits) weights.push_back((f - mean) / sdv);
            }
            for (int k = 0; k < n; ++k) {
                double gm = 0, gs = 0;
                for (int c = 0; c < B; ++c) {
                    gm += weights[c] * eps[c][k];
                    gs += weights[c] * (eps[c][k] * eps[c][k] - 1.0);
                }
                // Gaussian natural-gradient terms in mean and log standard deviation.
                const double divisor = rank_shaped ? 1.0 : B;
                const double scale_step = rank_shaped ? lr_sd / 2.0 : lr_sd;
                mu[k] = std::clamp(mu[k] + lr_mu * std::exp(logsd[k]) * gm / divisor, 0.0, 1.0);
                logsd[k] = std::clamp(logsd[k] + scale_step * gs / divisor, std::log(0.01), std::log(0.5));
            }
        }
    } else {
        throw std::runtime_error("method must be random, hill, cem, spsa, reinforce or es");
    }
    return log;
}

static bool json_game(std::ostream& o, const Task& t, const GameOut& g) {
    auto num = [&](double v) {
        if (v < 0) o << "null";
        else o << v;
    };
    o << "{\"map\":\"" << t.map << "\",\"class\":\"" << map_class(t.map) << "\",\"seed\":" << t.seed << ",\"civ\":\"" << t.civ
      << "\",\"status\":\"" << (g.failed ? "failed" : "played") << "\",\"end_time\":" << g.end_time;
    if (aoe::scoring::legacy_fitness()) o << ",\"fitness\":" << g.fitness;
    o << ",\"wonder\":";
    num(g.wonder);
    o << ",\"feudal\":";
    num(g.feudal);
    o << ",\"castle\":";
    num(g.castle);
    o << ",\"imperial\":";
    num(g.imperial);
    o << ",\"tc_idle_at_feudal\":";
    num(g.tc_idle_at_feudal);
    o << ",\"age\":\"" << g.age << "\",\"wonder_progress\":" << g.wonder_progress << ",\"gathered\":[" << g.gathered[0] << ","
      << g.gathered[1] << "," << g.gathered[2] << "," << g.gathered[3] << "],\"wall\":" << g.wall << ",\"commands\":";
    commands_json(o, g.commands);
    o << ",\"rejects\":";
    counts_json(o, g.rejects);
    o << ",\"probes\":";
    counts_json(o, g.probes);
    o << ",\"decisions\":" << g.decisions << ",\"disagree\":" << g.disagree;
    if (g.checklist.decisions > 0) {
        const auto& c = g.checklist;
        o << ",\"checklist\":{\"decisions\":" << c.decisions << ",\"checklist_illegal\":" << c.prior_illegal
          << ",\"checklist_forced\":" << c.forced << ",\"choice_decisions\":" << c.choice
          << ",\"overrides\":" << c.overrides << ",\"override_rate\":";
        const double rate = c.override_rate();
        auto rate_out = [&]() {
            if (std::isfinite(rate)) o << rate;
            else o << "null";
        };
        rate_out();
        o << "},\"prior_override_rate\":";
        rate_out();
    }
    if (!g.extra_json.empty()) o << ",\"extra\":" << g.extra_json;
    if (!g.transport_json.empty()) o << ",\"transport\":" << g.transport_json;
    if (!g.final_json.empty()) o << ",\"final\":" << g.final_json << ",\"snaps\":[" << g.snaps_json << "]";
    o << "}";
    return !g.failed;
}

static void assign_civs(std::vector<Task>& tasks, const std::string& civs, unsigned seed) {
    std::mt19937 rng(seed * 40503u + 11u);
    for (auto& t : tasks) {
        std::string fallback = civs == "random" ? CIVS[rng() % 8] : civs;
        if (!t.explicit_civ) t.civ = fallback;
    }
}

static bool g_civ_eval = false;
static bool g_skip_start_test = false;
static bool g_fast_test = false;

// transfer: fit on the train tasks, then play start and best vectors on the test tasks.
static int run_transfer(const std::string& method, const std::string& coords, const std::vector<Task>& train,
                         const std::vector<Task>& test, double horizon, int budget, unsigned rng_seed, const std::string& out_path) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> active = coord_set(coords);
    Vec start = search_start_vector();
    SearchLog log;
    g_objective_horizon = horizon;
    try {
        ledger::PhaseScope phase(ledger::Train);
        log = run_multimap(method, active, train, horizon, budget, rng_seed, start);
    } catch (const TrainingMatchFailure& error) {
        std::cerr << "transfer: " << error.what() << '\n';
        if (!out_path.empty()) {
            std::ofstream out(out_path);
            out << std::setprecision(10)
                << "{\"engine\":\"aoe2_cpp\",\"status\":\"failed\",\"phase\":\"train\",\"candidate_in_batch\":"
                << error.candidate << ",\"games\":[";
            for (size_t t = 0; t < train.size(); ++t) {
                if (t) out << ',';
                json_game(out, train[t], error.games[t]);
            }
            out << "]}\n";
            out.close();
            if (!out) std::cerr << "transfer: cannot write " << out_path << '\n';
        }
        return 1;
    }
    std::vector<Vec> pair{start, log.best};
    std::vector<std::vector<GameOut>> tr;
    {
        // Deterministic re-runs of the start and best vectors on the train tasks, which
        // the search already played; kept for the report, not charged to the budget.
        ledger::PhaseScope phase(ledger::Replay);
        tr = eval_batch(pair, train, horizon);
    }
    ledger::PhaseScope eval_phase(ledger::Eval);
    std::vector<std::vector<GameOut>> te(2);
    if (!test.empty()) {
        if (g_skip_start_test) {  // start vector on test is played once per split with playtasks
            std::vector<Vec> only{log.best};
            te[1] = eval_batch(only, test, horizon)[0];
            te[0] = std::vector<GameOut>(test.size());
        } else {
            te = eval_batch(pair, test, horizon);
        }
    }
    // Per-civ evaluation: every generator test seed under every civ.
    std::vector<Task> civ_tasks;
    if (g_civ_eval)
        for (auto& t : test)
            if (t.map == "gen")
                for (auto c : CIVS) civ_tasks.push_back({t.map, t.seed, c});
    auto ce = civ_tasks.empty() ? std::vector<std::vector<GameOut>>(2) : eval_batch(pair, civ_tasks, horizon);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::setprecision(6);
    std::cout << "transfer method " << method << " coords " << coords << " budget " << log.candidates << " train_tasks " << train.size()
              << " test_tasks " << test.size() << " wall_s " << wall << "\n";
    bool failed = false;
    for (const auto* batch : {&tr, &te, &ce})
        for (const auto& row : *batch) failed |= has_failed_matches(row);
    const auto print_fitness = [&](const std::vector<GameOut>& games) {
        if (has_failed_matches(games)) {
            std::cout << "unavailable";
        } else if (aoe::scoring::legacy_fitness()) {
            std::cout << mean_fit(games);
        } else {
            int wonders = 0;
            std::vector<double> t;
            for (const auto& g : games) {
                const bool done = g.wonder >= 0 && g.wonder <= horizon;
                wonders += done;
                t.push_back(done ? g.wonder : horizon);
            }
            std::sort(t.begin(), t.end());
            const size_t n = t.size();
            const double median = n == 0 ? horizon : (n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]));
            std::cout << "wonders " << wonders << "/" << n << " censored_median_s " << median;
        }
    };
    std::cout << "train start ";
    print_fitness(tr[0]);
    std::cout << " best ";
    print_fitness(tr[1]);
    std::cout << '\n';
    if (!test.empty()) {
        std::cout << "test start ";
        print_fitness(te[0]);
        std::cout << " best ";
        print_fitness(te[1]);
        std::cout << '\n';
    }
    for (size_t t = 0; t < test.size(); ++t) {
        std::cout << "test_task " << test[t].map << "@" << test[t].seed << " " << map_class(test[t].map);
        if (te[0][t].failed || te[1][t].failed) std::cout << " failed\n";
        else if (aoe::scoring::legacy_fitness())
            std::cout << " start " << te[0][t].fitness << " best " << te[1][t].fitness
                      << " wonder " << te[0][t].wonder << " -> " << te[1][t].wonder << '\n';
        else std::cout << " wonder " << te[0][t].wonder << " -> " << te[1][t].wonder << '\n';
    }
    if (out_path.empty()) return failed ? 1 : 0;
    std::ofstream o(out_path);
    o << std::setprecision(10);
    o << "{\"engine\":\"aoe2_cpp\",\"status\":\"" << (failed ? "failed" : "played")
      << "\",\"method\":\"" << method << "\",\"coords\":\"" << coords << "\",\"horizon\":" << horizon
      << ",\"budget_candidates\":" << log.candidates << ",\"rng\":" << rng_seed << ",\"wall_s\":" << wall << ",\"curve\":[";
    for (size_t i = 0; i < log.curve.size(); ++i) o << (i ? "," : "") << log.curve[i];
    o << "],\"best_vector\":[";
    for (int i = 0; i < NCOORD; ++i) o << (i ? "," : "") << log.best[i];
    o << "],\"train\":{\"start\":[";
    for (size_t t = 0; t < train.size(); ++t) { if (t) o << ","; json_game(o, train[t], tr[0][t]); }
    o << "],\"best\":[";
    for (size_t t = 0; t < train.size(); ++t) { if (t) o << ","; json_game(o, train[t], tr[1][t]); }
    o << "]},\"test\":{\"start\":[";
    for (size_t t = 0; t < test.size(); ++t) { if (t) o << ","; json_game(o, test[t], te[0][t]); }
    o << "],\"best\":[";
    for (size_t t = 0; t < test.size(); ++t) { if (t) o << ","; json_game(o, test[t], te[1][t]); }
    o << "]},\"civ_eval\":{\"start\":[";
    for (size_t t = 0; t < civ_tasks.size(); ++t) { if (t) o << ","; json_game(o, civ_tasks[t], ce[0][t]); }
    o << "],\"best\":[";
    for (size_t t = 0; t < civ_tasks.size(); ++t) { if (t) o << ","; json_game(o, civ_tasks[t], ce[1][t]); }
    o << "]},\"agg\":\"" << g_agg << "\",\"objective\":\"" << search_objective() << "\",\"train_tasks\":[";
    for (size_t t = 0; t < train.size(); ++t) o << (t ? "," : "") << "\"" << train[t].map << "@" << train[t].seed << ":" << train[t].civ << "\"";
    o << "]}\n";
    o.close();
    return failed || !o ? 1 : 0;
}


// ---------------------------------------------------------------------------
// Macro-action algorithms on the same tasks as the parameter searches (15 Nov 2026).
//   prior    the macro-action prior checklist, one action every 20 s
//   rollout_one   enumerate the first action, take one checklist step, then score
//   mcts     UCT over macro actions (same Mcts as the mcts command), rollouts by the prior
//   ac       linear softmax actor-critic over the macro-action catalog (59 actions in
//            WONDER_RACE_MDP.md; catalogs before 2026-11-28 had 67), trained on the train
//            tasks (multi-map), greedy at test; weights are written to JSON
//   acmcts   MCTS whose expansion order and rollouts use the trained actor instead of
//            the prior checklist (learned prior + search)
// Any of them can run with a micro vector: the micro coordinates of a searched vector
// replace the scripted villager/scout settings of the macro policy.
// ---------------------------------------------------------------------------
static bool g_macro_full_vector = false;
static void apply_micro(Policy& dst, const double* x) {
    if (g_macro_full_vector) {
        apply_search_vector(dst, x);
        return;
    }
    Policy t = dst;
    apply_search_vector(t, x);
    dst.landing_min_gold = t.landing_min_gold;
    dst.landing_min_stone = t.landing_min_stone;
    dst.boar_retreat_distance = t.boar_retreat_distance;
    dst.boar_lure_at = t.boar_lure_at;
    dst.sheep_at_tc_count = t.sheep_at_tc_count;
    dst.per_boar = t.per_boar;
    dst.builder_busy_weight = t.builder_busy_weight;
    dst.builder_carry_weight = t.builder_carry_weight;
    dst.boar_lure_max_distance = t.boar_lure_max_distance;
    dst.boar_lure_count = t.boar_lure_count;
    dst.lure_max_carry = t.lure_max_carry;
    dst.hunt_max_carry = t.hunt_max_carry;
    dst.boar_extra_hunters = t.boar_extra_hunters;
    dst.lure_include_returning = t.lure_include_returning;
    dst.max_villagers_per_node = t.max_villagers_per_node;
    dst.rebalance_count = t.rebalance_count;
    dst.rebalance_carry_limit = t.rebalance_carry_limit;
    dst.recent_hit_seconds = t.recent_hit_seconds;
    dst.per_sheep = t.per_sheep;
    dst.per_deer = t.per_deer;
    dst.sheep_herd_distance = t.sheep_herd_distance;
    dst.sheep_min_distance = t.sheep_min_distance;
    dst.deer_push_distance = t.deer_push_distance;
    dst.scout_duration = t.scout_duration;
    dst.hunt_vs_berry = t.hunt_vs_berry;
    dst.flee_hp_fraction = t.flee_hp_fraction;
    dst.sheep_scouting_count = t.sheep_scouting_count;
    dst.fight_back = t.fight_back;
    dst.flee_if_faster = t.flee_if_faster;
    dst.deer_push = t.deer_push;
    dst.scout_mode = t.scout_mode;
    dst.scout_then = t.scout_then;
    dst.idle_rule = t.idle_rule;
}

// macroeval MCTS settings (defaults are Mcts's own: c 0.3, lookahead 240 s, depth 3) and
// the macro decision interval (20 s unless --interval is given to macroeval).
static double g_mcts_c = 0.3;
static double g_mcts_lookahead = 240;
static int g_mcts_depth = 3;
static double g_macro_interval = 20;
static MacroEnv make_macro_env(const Task& t, double horizon) {
    default_civ() = t.civ;
    MacroEnv env(t.seed, horizon, 0.5, g_play_legacy, MECH, t.map == "gen" ? "" : t.map, 1);
    env.enable_wonder(horizon);
    env.interval = g_macro_interval;
    env.pol.landing_rule = g_landing_rule;
    return env;
}

// Batch REINFORCE with a linear critic baseline (actor-critic with Monte Carlo returns).
// Episodes cycle over the train tasks; 8 run in parallel per update.
static AcModel new_ac(const Task& probe_task, double beta0) {
    AcModel m;
    m.A = static_cast<int>(macro_action_names().size());
    {
        MacroEnv probe = make_macro_env(probe_task, 60);
        m.F = static_cast<int>(macro_features(probe).size());
    }
    m.W.assign(m.A * m.F, 0.0);
    m.w.assign(m.F, 0.0);
    m.beta = beta0;
    return m;
}

// Set when the game ledger refused an actor-critic training episode (the batch then
// trains on fewer trajectories, and macroeval exits with an error).
static std::atomic<bool> ledger_refused_in_training{false};

// Continues training m from episode done_eps up to episodes (v5: checkpoints call this in steps).
// Actor training reward (macroeval --actor-reward): "cpp" keeps the age rewards on the
// episode's last step (MacroEnv::keep_age_rewards); "cpp_takeback" is the reward before
// 23 Dec 2026, whose last step took back two thirds of them.
static std::string g_actor_reward = "cpp";

static void train_ac_more(AcModel& m, const std::vector<Task>& train, int done_eps, int episodes, double horizon, const double* micro,
                          std::vector<double>* curve) {
    const int B = 8;
    int batch_i = done_eps / B;
    while (done_eps < episodes) {
        int nb = std::min(B, episodes - done_eps);
        struct Step { std::vector<double> phi; std::vector<int> legal; int act, prior; double rew; };
        std::vector<std::vector<Step>> trajs(nb);
        std::vector<double> rets(nb, 0.0);
        std::atomic<int> next{0};
        auto worker = [&] {
            for (;;) {
                int e = next.fetch_add(1);
                if (e >= nb) return;
                const Task& t = train[(done_eps + e) % train.size()];
                if (!ledger::start_game(ledger::Train, horizon)) {
                    ledger_refused_in_training = true;
                    continue;
                }
                MacroEnv env = make_macro_env(t, horizon);
                env.keep_age_rewards = g_actor_reward == "cpp";
                if (micro) apply_micro(env.pol, micro);
                PyRandom rng(1000003LL * (batch_i + 1) + e);
                while (!env.done && env.sim.time + 1e-9 < horizon) {
                    Step st;
                    st.act = static_cast<int>(m.logits_pick(env, false, &rng, &st.phi, &st.legal, &st.prior));
                    st.rew = env.step(st.act);
                    trajs[e].push_back(std::move(st));
                }
                rets[e] = env.ret;
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < std::min(g_threads, nb); ++i) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        std::vector<double> gW(m.A * m.F, 0.0), gw(m.F, 0.0);
        double gb = 0;
        int steps = 0;
        for (auto& tr : trajs) {
            double run = 0;
            std::vector<double> G(tr.size());
            for (int t = (int)tr.size() - 1; t >= 0; --t) G[t] = (run += tr[t].rew);
            for (size_t t = 0; t < tr.size(); ++t) {
                const Step& st = tr[t];
                double v = 0;
                for (int f = 0; f < m.F; ++f) v += m.w[f] * st.phi[f];
                double adv = G[t] - v;
                double mx = -1e300, sm = 0;
                std::vector<double> pr(m.A, 0.0);
                for (int a : st.legal) {
                    double z = (a == st.prior ? m.beta : 0);
                    for (int f = 0; f < m.F; ++f) z += m.W[a * m.F + f] * st.phi[f];
                    pr[a] = z;
                    mx = std::max(mx, z);
                }
                for (int a : st.legal) sm += (pr[a] = std::exp(pr[a] - mx));
                for (int a : st.legal) {
                    double d = ((a == st.act) - pr[a] / sm) * adv;
                    for (int f = 0; f < m.F; ++f) gW[a * m.F + f] += d * st.phi[f];
                    if (a == st.prior) gb += d;
                }
                for (int f = 0; f < m.F; ++f) gw[f] += adv * st.phi[f];
                ++steps;
            }
        }
        if (steps > 0) {
            for (int i = 0; i < m.A * m.F; ++i) m.W[i] += g_ac_lr * gW[i] / steps;
            m.beta += 0.03 * gb / steps;
            for (int f = 0; f < m.F; ++f) m.w[f] += 0.05 * gw[f] / steps;
        }
        double mean_ret = 0;
        for (double r : rets) mean_ret += r / nb;
        if (curve) curve->push_back(mean_ret);
        std::cout << "ac batch " << batch_i << " episodes " << done_eps + nb << " mean_return " << mean_ret << " beta " << m.beta << "\n" << std::flush;
        done_eps += nb;
        ++batch_i;
    }
}

static AcModel train_ac(const std::vector<Task>& train, int episodes, double horizon, const double* micro, double beta0,
                        std::vector<double>* curve) {
    AcModel m = new_ac(train[0], beta0);
    train_ac_more(m, train, 0, episodes, horizon, micro, curve);
    return m;
}

static void save_ac(const AcModel& m, const std::string& path) {
    std::ofstream o(path);
    o << std::setprecision(12) << "{\"actions\":" << m.A << ",\"features\":" << m.F << ",\"beta\":" << m.beta << ",\"W\":[";
    for (size_t i = 0; i < m.W.size(); ++i) o << (i ? "," : "") << m.W[i];
    o << "],\"w\":[";
    for (size_t i = 0; i < m.w.size(); ++i) o << (i ? "," : "") << m.w[i];
    o << "],\"action_names\":[";
    const auto& names = macro_action_names();
    for (size_t i = 0; i < names.size(); ++i) o << (i ? "," : "") << "\"" << names[i] << "\"";
    o << "]}\n";
}

static int g_mcts_sims = 4;
// macroeval --checklist-nudge off: MCTS and acmcts stop expanding the
// checklist's (or actor's) action first, and the ac actor starts with no
// logit bonus on the checklist action. Default on (unchanged behaviour).
static bool g_checklist_nudge = true;
static int g_successor_samples = 1;
static int g_sample_depth = 2;

// One test match of a macro algorithm.
static GameOut play_macro_task(const Task& task, const std::string& algo, const double* micro, const AcModel* ac, double horizon) {
    GameOut g;
    auto t0 = std::chrono::steady_clock::now();
    if (!ledger::start_game(horizon)) {
        g.failed = true;
        std::cerr << task.map << "@" << task.seed << " refused: train game budget exhausted\n";
        return g;
    }
    try {
        MacroEnv env = make_macro_env(task, horizon);
        env.sim.trace_landings = g_trace_landings;
        if (micro) apply_micro(env.pol, micro);
        if ((algo == "ac" || algo == "acmcts") && !ac) throw std::runtime_error("ac model missing");
        if (algo == "acmcts") {
            const AcModel* model = ac;
            env.prior_fn = std::make_shared<std::function<int(MacroEnv&)>>([model](MacroEnv& e) {
                return static_cast<int>(model->logits_pick(e, true, nullptr, nullptr, nullptr, nullptr));
            });
        }
        Mcts search(g_mcts_sims, static_cast<uint32_t>(task.seed));
        search.prior_first = g_checklist_nudge;
        search.c = g_mcts_c;
        search.lookahead = g_mcts_lookahead;
        search.max_depth = g_mcts_depth;
        std::ostringstream snaps;
        snaps << std::setprecision(8);
        double next_snap = g_snap_every;
        int nsnap = 0;
        while (!env.done && env.sim.time + 1e-9 < horizon) {
            // The checklist's action and the legal set, read on a copy so the
            // measurement cannot change the game. For acmcts, prior_fn points
            // at the actor, so it is cleared to get the hand-written checklist.
            int checklist_action;
            std::vector<int> checklist_legal;
            {
                MacroEnv probe = env;
                probe.prior_fn.reset();
                checklist_legal = probe.legal_indices();
                checklist_action = probe.prior_index();
            }
            int prior = -1;
            int action;
            if (algo == "prior") {
                action = prior = env.prior_index();
            } else if (algo == "rollout_one") {
                prior = env.prior_index();
                action = scored_rollout_lookahead(env, 1).action;
            } else if (algo == "rollout_completion") {
                prior = env.prior_index();
                action = scored_completion_rollout(env, 1).action;
            } else if (algo == "rollout_time") {
                prior = env.prior_index();
                action = scored_time_rollout(env, 1).action;
            } else if (algo == "forward_two") {
                prior = env.prior_index();
                action = scored_forward_search(env).action;
            } else if (algo == "open_loop_three") {
                prior = env.prior_index();
                action = plan_online_action("open_loop", env);
            } else if (algo == "branch_bound_two") {
                prior = env.prior_index();
                action = plan_online_action("branch_and_bound", env);
            } else if (algo == "sampled_successors") {
                prior = env.prior_index();
                unsigned sample_seed = static_cast<unsigned>(task.seed) ^ static_cast<unsigned>(env.sim.tick * 7919u);
                action = scored_sampled_successors(env, g_successor_samples, g_sample_depth, sample_seed).action;
            } else if (algo == "ac") {
                action = static_cast<int>(ac->logits_pick(env, true, nullptr, nullptr, nullptr, &prior));
            } else {
                const MctsPick pick = search.choose_pick(env);
                action = pick.action;
                prior = pick.prior_action;
            }
            ++g.decisions;
            if (prior >= 0 && action != prior) ++g.disagree;
            g.checklist.add(checklist_legal, checklist_action, action, false);
            env.step(action);
            if (g.tc_idle_at_feudal < 0 && env.sim.players[1].age != "dark") g.tc_idle_at_feudal = env.sim.players[1].tc_idle_seconds;
            if ((g_dataset || g_keep_snaps) && snapshot_due(env.sim.time, next_snap)) {
                if (nsnap++) snaps << ",";
                snapshot_json(snaps, env.sim);
            }
        }
        double x[NCOORD];
        start_vector(x);
        if (micro)
            for (int i = 0; i < NCOORD; ++i) x[i] = micro[i];
        score_and_log(task, x, env.sim, horizon, g, snaps.str(), algo + (micro ? "+micro" : ""));
    } catch (const std::exception& ex) {
        g.failed = true;
        std::cerr << task.map << "@" << task.seed << " " << algo << " failed " << ex.what() << "\n";
    }
    g.wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return g;
}

static std::vector<GameOut> eval_macro(const std::vector<Task>& tasks, const std::string& algo, const double* micro, const AcModel* ac, double horizon) {
    std::vector<GameOut> out(tasks.size());
    std::atomic<size_t> next{0};
    auto worker = [&] {
        for (;;) {
            size_t k = next.fetch_add(1);
            if (k >= tasks.size()) return;
            out[k] = play_macro_task(tasks[k], algo, micro, ac, horizon);
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < std::max(1, g_threads); ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    return out;
}

static void run_ac(int seed, double seconds, double tick, int legacy, std::vector<int>* actions = nullptr, bool wonder = false, int episodes = 4) {
    const int A = static_cast<int>(macro_action_names().size()), F = 27;
    std::vector<double> W(A * F, 0.0), w(F, 0.0);
    double beta = 0;
    PyRandom rng(static_cast<long long>(seed) + 1);
        auto features = [&](MacroEnv& env) { return macro_features(env); };
    std::vector<double> gW(A * F), gw(F);
    double gb = 0;
    int nsteps = 0;
    for (int ep = 0; ep < episodes; ++ep) {
        MacroEnv env(seed, seconds, tick, legacy != 0, MECH, g_named_map, g_match_players);
        env.interval = 30;
        if (wonder) env.enable_wonder(seconds);
        struct Step {
            std::vector<double> phi;
            std::vector<uint8_t> mask;
            int act;
            int prior;
            double rew;
        };
        std::vector<Step> traj;
        while (!env.done && env.sim.time + 1e-9 < seconds) {
            auto phi = features(env);
            auto legal = env.legal_indices();
            int prior = env.prior_index();
            std::vector<uint8_t> mask(A, 0);
            for (int a : legal) mask[a] = 1;
            std::vector<double> logits(A, -1e9);
            double m = -1e300;
            for (int a : legal) {
                double z = (a == prior ? beta : 0);
                for (int f = 0; f < F; ++f) z += W[a * F + f] * phi[f];
                logits[a] = z;
                m = std::max(m, z);
            }
            double sum = 0;
            std::vector<double> p(A, 0);
            for (int a : legal) {
                p[a] = std::exp(logits[a] - m);
                sum += p[a];
            }
            for (int a : legal) p[a] /= sum;
            double u = rng.random(), acc = 0;
            int act = legal.front();
            for (int a : legal) {
                acc += p[a];
                if (u <= acc) {
                    act = a;
                    break;
                }
            }
            double rew = env.step(act);
            if (actions) actions->push_back(act);
            traj.push_back({phi, mask, act, prior, rew});
        }
        if (episodes == 1) print_summary(env.sim);
        std::vector<double> G(traj.size());
        double run = 0;
        for (int t = (int)traj.size() - 1; t >= 0; --t) {
            run = traj[t].rew + run;
            G[t] = run;
        }
        for (int t = 0; t < (int)traj.size(); ++t) {
            double v = 0;
            for (int f = 0; f < F; ++f) v += w[f] * traj[t].phi[f];
            double adv = G[t] - v;
            std::vector<int> legal;
            for (int a = 0; a < A; ++a)
                if (traj[t].mask[a]) legal.push_back(a);
            std::vector<double> prob(A, 0);
            double mx = -1e300, sm = 0;
            for (int a : legal) {
                double z = (a == traj[t].prior ? beta : 0);
                for (int f = 0; f < F; ++f) z += W[a * F + f] * traj[t].phi[f];
                mx = std::max(mx, z);
            }
            for (int a : legal) {
                double z = (a == traj[t].prior ? beta : 0);
                for (int f = 0; f < F; ++f) z += W[a * F + f] * traj[t].phi[f];
                prob[a] = std::exp(z - mx);
                sm += prob[a];
            }
            for (int a : legal) prob[a] /= sm;
            for (int a : legal) {
                double d = ((a == traj[t].act) - prob[a]) * adv;
                for (int f = 0; f < F; ++f) gW[a * F + f] += d * traj[t].phi[f];
                if (a == traj[t].prior) gb += d;
            }
            for (int f = 0; f < F; ++f) gw[f] += (G[t] - v) * traj[t].phi[f];
            ++nsteps;
        }
    }
    if (nsteps > 0) {
        for (double& x : gW) x /= nsteps;
        gb /= nsteps;
        for (double& x : gw) x /= nsteps;
        for (int i = 0; i < A * F; ++i) W[i] += 0.03 * gW[i];
        beta += 0.03 * gb;
        for (int f = 0; f < F; ++f) w[f] += 0.05 * gw[f];
    }
    std::cout << "steps " << nsteps << "\n";
    std::cout << "games " << episodes << "\n";
}

static int run_command(int argc, char** argv);

// Strips the options accepted by every command, runs the command, then writes the
// ledger. Options:
//   --legacy-fitness         use and report the old fitness score (see scoring_mode.hpp)
//   --ledger-out FILE        write the game ledger JSON here when the command ends
//   --ledger-train-cap N     refuse train + select games beyond N
//   --ledger-phase P         phase for games the command does not label itself
//                            (train, select, eval, replay or other; default other)
static int run_with_ledger(int argc, char** argv) {
    std::vector<char*> args;
    std::string ledger_out;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--legacy-fitness") {
            aoe::scoring::legacy_fitness() = true;
            continue;
        }
        if (a == "--ledger-out" || a == "--ledger-train-cap" || a == "--ledger-phase") {
            if (i + 1 >= argc) {
                std::cerr << a << " needs a value\n";
                return 2;
            }
            std::string v = argv[++i];
            if (a == "--ledger-out") ledger_out = v;
            else if (a == "--ledger-train-cap") {
                long cap = -1;
                try { cap = std::stol(v); } catch (const std::exception&) {}
                if (cap < 1) {
                    std::cerr << "--ledger-train-cap must be a positive integer\n";
                    return 2;
                }
                ledger::set_train_cap(cap);
            } else {
                ledger::Phase p;
                if (!ledger::parse_phase(v, p)) {
                    std::cerr << "--ledger-phase must be train, select, eval, replay or other\n";
                    return 2;
                }
                ledger::set_phase(p);
            }
            continue;
        }
        args.push_back(argv[i]);
    }
    args.push_back(nullptr);
    int rc = 1;
    try {
        rc = run_command(static_cast<int>(args.size()) - 1, args.data());
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        rc = 1;
    }
    if (!ledger_out.empty() && !ledger::write_json(ledger_out)) {
        std::cerr << "cannot write " << ledger_out << "\n";
        if (rc == 0) rc = 1;
    }
    if (ledger::state().refused > 0 && rc == 0) rc = 3;
    return rc;
}

static int run_command(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    std::string cmd = argv[1];
    // rl_train has its own arg parser; dispatch before the main parser touches argv
    if (cmd == "rl_train") {
        try { return run_rl_train(argc, argv); }
        catch (const std::exception& e) {
            std::cerr << "rl_train failed: " << e.what() << "\n";
            return 1;
        }
    }
    int seed = 7000;
    double seconds = (cmd == "wonder" || cmd == "pg" || cmd == "rl") ? 3600 : 300, tick = 0.5;
    int legacy = (cmd == "prior" || cmd == "wonder") ? 1 : 0;
    int sims = 4, depth = 3, rng_seed = 0, wonder_mode = 0, eval_only = 0, episodes = 4, players = 1;
    bool seconds_set = false;
    double interval = 30, lookahead = 240, mcts_c = 0.3;
    bool interval_set = false, lookahead_set = false, depth_set = false;
    std::string search_method = "all";
    double macro_prior_bonus = 2.0;  // macroeval ac actor's starting logit bonus on the checklist action
    bool macro_prior_bonus_set = false;
    std::string events_path;
    std::string map_name;
    std::string split = "A", train_spec, test_spec, coords = "all", vector_path, civ = "generic", civs_mode, dataset_path, ac_out_path;
    std::string vectors_path, tasks_spec, ac_ckpt_spec;  // v5: evalvecs and AC checkpoints
    std::string ac_in_path, leaf_model_path, time_model_path;
    int budget = 48;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) {
            if (i + 1 >= argc) throw std::runtime_error(name);
            return std::string(argv[++i]);
        };
        if (a == "--time-model") time_model_path = need("--time-model");
        else if (a == "--leaf-model") leaf_model_path = need("--leaf-model");
        else if (a == "--successor-samples") g_successor_samples = std::stoi(need("--successor-samples"));
        else if (a == "--sample-depth") g_sample_depth = std::stoi(need("--sample-depth"));
        else if (a == "--seed") seed = std::stoi(need("--seed"));
        else if (a == "--seconds") {
            seconds = std::stod(need("--seconds"));
            seconds_set = true;
        }
        else if (a == "--tick") tick = std::stod(need("--tick"));
        else if (a == "--legacy") legacy = std::stoi(need("--legacy"));
        else if (a == "--events") events_path = need("--events");
        else if (a == "--sims") sims = std::stoi(need("--sims"));
        else if (a == "--interval") { interval = std::stod(need("--interval")); interval_set = true; }
        else if (a == "--lookahead") { lookahead = std::stod(need("--lookahead")); lookahead_set = true; }
        else if (a == "--depth") { depth = std::stoi(need("--depth")); depth_set = true; }
        else if (a == "--mcts-c") mcts_c = std::stod(need("--mcts-c"));
        else if (a == "--actor-reward") {
            g_actor_reward = need("--actor-reward");
            if (g_actor_reward != "cpp" && g_actor_reward != "cpp_takeback")
                throw std::runtime_error("--actor-reward must be cpp or cpp_takeback");
        }
        else if (a == "--rng") rng_seed = std::stoi(need("--rng"));
        else if (a == "--out") events_path = need("--out");
        else if (a == "--snapshot") set_snapshot_path(need("--snapshot"));
        else if (a == "--wonder") wonder_mode = 1;
        else if (a == "--eval") eval_only = 1;
        else if (a == "--games") g_game_budget = std::stoi(need("--games"));
        else if (a == "--snapshot-dir") g_snapshot_dir = need("--snapshot-dir");
        else if (a == "--episodes") episodes = std::stoi(need("--episodes"));
        else if (a == "--method") search_method = need("--method");
        else if (a == "--map") map_name = need("--map");
        else if (a == "--players") players = std::stoi(need("--players"));
        else if (a == "--split") split = need("--split");
        else if (a == "--train") train_spec = need("--train");
        else if (a == "--test") test_spec = need("--test");
        else if (a == "--coords") coords = need("--coords");
        else if (a == "--threads") g_threads = std::stoi(need("--threads"));
        else if (a == "--budget") budget = std::stoi(need("--budget"));
        else if (a == "--vector") vector_path = need("--vector");
        else if (a == "--civ") civ = need("--civ");
        else if (a == "--civs") civs_mode = need("--civs");
        else if (a == "--civ-eval") g_civ_eval = true;
        else if (a == "--skip-start-test") g_skip_start_test = true;
        else if (a == "--fast-test") g_fast_test = true;
        else if (a == "--init") g_init_path = need("--init");
        else if (a == "--step") g_step = std::stod(need("--step"));
        else if (a == "--ac-out") ac_out_path = need("--ac-out");
        else if (a == "--ac-in") ac_in_path = need("--ac-in");
        else if (a == "--macro-vector") {
            vector_path = need("--macro-vector");
            g_macro_full_vector = true;
        }
        else if (a == "--micro") vector_path = need("--micro");
        else if (a == "--reach") g_play_legacy = need("--reach") == "legacy";
        else if (a == "--checklist-nudge") {
            const std::string value = need("--checklist-nudge");
            if (value != "on" && value != "off") {
                std::cerr << "--checklist-nudge must be on or off\n";
                return 1;
            }
            g_checklist_nudge = value == "on";
        }
        else if (a == "--prior-bonus-init") {
            const std::string value = need("--prior-bonus-init");
            std::size_t consumed = 0;
            try {
                macro_prior_bonus = std::stod(value, &consumed);
            } catch (const std::logic_error&) {
                consumed = 0;
            }
            if (consumed != value.size() || !std::isfinite(macro_prior_bonus)) {
                std::cerr << "--prior-bonus-init must be a finite number\n";
                return 1;
            }
            macro_prior_bonus_set = true;
        }
        else if (a == "--train-all-maps") g_train_exclude_slow = false;
        else if (a == "--agg") {
            g_agg = need("--agg");
            if (g_agg != "mean" && g_agg != "cvar25") throw std::runtime_error("--agg must be mean or cvar25");
            if (g_agg == "cvar25" && !aoe::scoring::legacy_fitness())
                throw std::runtime_error("--agg cvar25 averages the fitness score and needs --legacy-fitness");
        }
        else if (a == "--objective") {
            g_objective = need("--objective");
            if (g_objective != "fitness" && g_objective != "wonders")
                throw std::runtime_error("--objective must be fitness or wonders");
            if (g_objective == "fitness" && !aoe::scoring::legacy_fitness())
                throw std::runtime_error("--objective fitness needs --legacy-fitness");
        }
        else if (a == "--tag") g_tag = need("--tag");
        else if (a == "--snap-every") {
            const std::string value = need("--snap-every");
            std::size_t consumed = 0;
            try {
                g_snap_every = std::stod(value, &consumed);
            } catch (const std::logic_error&) {
                consumed = 0;
            }
            if (consumed != value.size() || !std::isfinite(g_snap_every) || g_snap_every <= 0) {
                std::cerr << "--snap-every must be positive and finite\n";
                return 1;
            }
        }
        else if (a == "--dataset") dataset_path = need("--dataset");
        else if (a == "--vectors") vectors_path = need("--vectors");
        else if (a == "--tasks") tasks_spec = need("--tasks");
        else if (a == "--landing-rule") g_landing_rule = std::stoi(need("--landing-rule"));
        else if (a == "--ac-lr") g_ac_lr = std::stod(need("--ac-lr"));
        else if (a == "--ac-checkpoints") ac_ckpt_spec = need("--ac-checkpoints");
        else if (a == "--keep-snaps") g_keep_snaps = true;
        else if (a == "--trace-landings") g_trace_landings = true;
        else if (a == "--at") ac_ckpt_spec = need("--at");
        else {
            usage();
            return 2;
        }
    }
    if (wonder_mode && !seconds_set) seconds = 3600;
    g_logged_legacy = legacy;
    g_match_players = players;
    if (map_name == "gen") map_name.clear();
    if (!map_name.empty() && !named_map_key(map_name)) {
        std::cerr << "unknown map " << map_name << "\n";
        return 2;
    }
    g_named_map = map_name;
    if (!civ_table().count(civ)) {
        std::cerr << "unknown civ " << civ << "\n";
        return 2;
    }
    default_civ() = civ;
    std::ofstream dataset_file;
    if (!dataset_path.empty()) {
        dataset_file.open(dataset_path, std::ios::app);
        g_dataset = &dataset_file;
    }
    if (g_tag.empty()) g_tag = cmd + ":" + search_method;
    auto t0 = std::chrono::steady_clock::now();
    if (cmd == "policy_bounds") {
        std::cout << std::setprecision(17) << "{\"n\":" << NCOORD << ",\"lo\":[";
        for (int i = 0; i < NCOORD; ++i) std::cout << (i ? "," : "") << BOX_LO[i];
        std::cout << "],\"hi\":[";
        for (int i = 0; i < NCOORD; ++i) std::cout << (i ? "," : "") << BOX_HI[i];
        std::cout << "],\"integer\":[";
        for (int i = 0; i < NCOORD; ++i) std::cout << (i ? "," : "") << BOX_INT[i];
        std::cout << "]}\n";
        return 0;
    }
    if (cmd == "startvec") {
        Vec x;
        start_vector(x.data());
        for (int i = 0; i < NCOORD; ++i) std::cout << (i ? " " : "") << x[i];
        std::cout << "\n";
        return 0;
    }
    if (cmd == "presets") {
        // Guide build orders (Python PRESETS) on generator seeds; times and where villager time went
        // before the Feudal click. presets --seed FIRST --games N --reach fixed|legacy
        struct Pre { const char* name; int cap, fbw, berry, w0, w1, w2, w3, g1, g2, loom, lure, mill, lumber, barracks, castle, farm_at, farms; };
        const Pre pres[] = {
            {"scouts_20pop", 20, 6, 4, 3, 12, 14, 16, 3, 6, 16, 8, 12, 7, 18, 30, 24, 6},
            {"fast_castle_28", 26, 6, 4, 4, 10, 14, 16, 5, 8, -1, 9, 13, 7, 16, 28, 24, 6},
            {"boom_30", 30, 6, 5, 5, 12, 16, 18, 3, 8, 18, 9, 10, 6, 16, 40, 22, 10},
        };
        int ngames = std::max(1, episodes);
        std::cout << "preset\tseed\tfeudal_click\tfeudal_done\tcastle_click\tcastle_done\tvillagers_at_click\ttc_idle_before_click"
                     "\tvill_idle_s\tvill_walk_s\tvill_stuck_s\tvill_work_s\n";
        for (const Pre& pr : pres) {
            for (int k = 0; k < ngames; ++k) {
                int sd = seed + k;
                Simulation sim(sd, 0.5, 120, 1, "none", -1, true, g_play_legacy, MECH, "");
                Policy pol = Policy::boom_rule();
                pol.feudal_villager_count = 0;
                pol.villager_cap = pr.cap; pol.food_before_wood = pr.fbw; pol.berry_villagers = pr.berry;
                pol.wood_stage[0] = pr.w0; pol.wood_stage[1] = pr.w1; pol.wood_stage[2] = pr.w2; pol.wood_stage[3] = pr.w3;
                pol.gold_at[1] = pr.g1; pol.gold_at[2] = pr.g2; pol.loom_at = pr.loom; pol.boar_lure_at = pr.lure;
                pol.mill_at = pr.mill; pol.lumber_at = pr.lumber; pol.barracks_at = pr.barracks;
                pol.castle_villager_count = pr.castle; pol.farm_at = pr.farm_at; pol.farm_count = pr.farms;
                double click = -1, tc_idle = 0, vi = 0, vw = 0, vs = 0, va = 0;
                int nv_click = 0;
                sim.run_until(1800, [&](Simulation& s) {
                    pol.update(s);
                    if (click < 0) {
                        for (auto& q : s.players[1].queue)
                            if (q.kind == "feudal_age") click = s.time;
                        if (click >= 0) {
                            tc_idle = s.players[1].tc_idle_seconds;
                            for (int id : s.villagers.order)
                                if (const Villager* v = s.villagers.get(id); v && v->owner == 1) {
                                    ++nv_click; vi += v->idle_seconds; vw += v->walking_seconds; vs += v->stuck_seconds; va += v->active_seconds;
                                }
                        }
                    }
                });
                auto t = [&](const char* kind, const char* r) { double x = age_time(sim, kind, r); return x; };
                std::cout << pr.name << "\t" << sd << "\t" << click << "\t" << t("research_completed", "feudal_age") << "\t"
                          << t("research_started", "castle_age") << "\t" << t("research_completed", "castle_age") << "\t" << nv_click << "\t"
                          << tc_idle << "\t" << vi << "\t" << vw << "\t" << vs << "\t" << va << "\n" << std::flush;
            }
        }
        return 0;
    }
    if (cmd == "evalvecs") {
        // v5: evalvecs --vectors FILE (one vector per line) --tasks map@seed:civ,... [--seconds T] [--threads N]
        //     [--snap-every S] [--landing-rule 0|1] --out FILE.jsonl. One line per (vector, task) with the
        //     outcome, the end snapshot and the timeline. Used by analysis/search_driver.py.
        g_keep_snaps = true;
        std::vector<Vec> cands;
        std::vector<std::vector<double>> phase_lines;
        {
            std::ifstream in(vectors_path);
            if (!in) throw std::runtime_error("cannot read " + vectors_path);
            std::string line;
            while (std::getline(in, line)) {
                if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                std::vector<double> values;
                if (!append_vector_line(line, values)) throw std::runtime_error("invalid vector in " + vectors_path);
                int base = base_vector_size(values.size());
                if (!base) throw std::runtime_error("invalid vector length in " + vectors_path);
                Vec x;
                start_vector(x.data());
                for (int i = 0; i < base; ++i) x[i] = clip_coord(i, values[i]);
                cands.push_back(x);
                phase_lines.emplace_back(values.begin() + base, values.end());
            }
        }
        for (size_t c = 0; c < cands.size(); ++c)  // v12: per-age micro sets (pointers are stable now)
            if (!phase_lines[c].empty()) g_phase_micro[cands[c].data()] = phase_lines[c];
        std::vector<Task> tasks = parse_tasks(tasks_spec);
        double horizon = seconds_set ? seconds : 3600;
        std::ofstream o(events_path);
        if (!o) {
            std::cerr << "evalvecs: cannot open output file " << events_path << "\n";
            return 1;
        }
        auto res = eval_batch(cands, tasks, horizon);
        bool failed = false;
        o << std::setprecision(10);
        for (size_t c = 0; c < cands.size(); ++c)
            for (size_t t = 0; t < tasks.size(); ++t) {
                o << "{\"cand\":" << c << ",\"task\":" << t << ",\"horizon\":" << horizon << ",\"game\":";
                failed |= !json_game(o, tasks[t], res[c][t]);
                o << "}\n";
            }
        o.close();
        if (!o) {
            std::cerr << "evalvecs: failed to write output file " << events_path << "\n";
            return 1;
        }
        return failed ? 1 : 0;
    }
    if (cmd == "dumpstate") {
        // v7 (16 Nov 2026): full state of one game at chosen times, for map images.
        // dumpstate --tasks map@seed:civ [--vector FILE] [--landing-rule R] --at t1,t2,... --out FILE.json
        std::vector<Task> tasks = parse_tasks(tasks_spec);
        if (tasks.empty()) throw std::runtime_error("dumpstate needs --tasks");
        const Task& task = tasks[0];
        Vec x;
        start_vector(x.data());
        if (!vector_path.empty() && !read_vector_file(vector_path, x.data())) throw std::runtime_error("cannot read " + vector_path);
        std::vector<double> ats;
        {
            std::stringstream ss(ac_ckpt_spec.empty() ? std::string("0") : ac_ckpt_spec);
            std::string a;
            while (std::getline(ss, a, ',')) ats.push_back(std::stod(a));
        }
        default_civ() = task.civ;
        Simulation sim(task.seed, 0.5, 120, 1, "none", -1, true, g_play_legacy, MECH, task.map == "gen" ? "" : task.map);
        sim.victory_mode = "wonder_race";
        Policy pol = Policy::boom_rule();
        apply_search_vector(pol, x.data());
        pol.landing_rule = g_landing_rule;
        std::ofstream o(events_path);
        o << std::setprecision(6) << "{\"map\":\"" << task.map << "\",\"seed\":" << task.seed << ",\"civ\":\"" << task.civ << "\",\"width\":" << sim.world.width
          << ",\"height\":" << sim.world.height << ",\"water\":\"";
        for (int i = 0; i < sim.world.width * sim.world.height; ++i) o << (sim.world.water[i] ? '1' : '0');
        o << "\",\"frames\":[";
        size_t next = 0;
        int nf = 0;
        auto dump = [&](Simulation& s) {
            const Player& p = s.players[1];
            if (!s.world.blocked_valid) s.world.recompute_blocked();
            if (!s.world.region_valid) s.world.recompute_regions();
            o << (nf++ ? "," : "") << "{\"t\":" << s.time << ",\"age\":\"" << p.age << "\",\"stock\":[" << p.stock[0] << "," << p.stock[1] << "," << p.stock[2] << ","
              << p.stock[3] << "],\"explored\":\"";
            for (int i = 0; i < s.world.width * s.world.height; ++i) o << (p.fog.explored.empty() || p.fog.explored[i] ? '1' : '0');
            o << "\",\"region\":[";
            for (int i = 0; i < s.world.width * s.world.height; ++i) o << (i ? "," : "") << s.world.region[i];
            o << "],\"resources\":[";
            bool first = true;
            for (int id : s.world.resources.order) {
                const ResourceNode* n = s.world.resources.get(id);
                if (!n || !(n->amount > 0)) continue;
                o << (first ? "" : ",") << "[\"" << n->kind << "\"," << n->position.x << "," << n->position.y << "," << n->amount << "]";
                first = false;
            }
            o << "],\"buildings\":[";
            first = true;
            for (int id : s.world.buildings.order) {
                const Building* b = s.world.buildings.get(id);
                if (!b) continue;
                o << (first ? "" : ",") << "[\"" << b->kind << "\"," << b->position.x << "," << b->position.y << "," << b->width << "," << b->height << ","
                  << b->owner << "," << b->progress << "]";
                first = false;
            }
            o << "],\"villagers\":[";
            first = true;
            for (int id : s.villagers.order) {
                const Villager* v = s.villagers.get(id);
                if (!v) continue;
                std::string task_kind = "other";
                if (v->mode == VMode::Idle) task_kind = "idle";
                else if (v->mode == VMode::Build || v->mode == VMode::WalkBuild) task_kind = "build";
                else if (v->mode == VMode::Flee) task_kind = "explore";
                else if (v->mode == VMode::Aboard || v->mode == VMode::Boarding) task_kind = "ship";
                else if (const ResourceNode* n = s.world.resources.get(v->target_id)) task_kind = n->kind;
                else if (v->mode == VMode::Return) task_kind = std::string(resource_name(v->carried_kind));
                // v9: 5th field 1 while gathering (VMode::Gather), 6th-7th the target node's position (-1 if none),
                // 8th 1 while depositing-bound (VMode::Return) with the target building's id in the 9th.
                const ResourceNode* tn = v->target_id >= 0 ? s.world.resources.get(v->target_id) : nullptr;
                o << (first ? "" : ",") << "[" << v->position.x << "," << v->position.y << ",\"" << task_kind << "\"," << v->owner << ","
                  << (v->mode == VMode::Gather ? 1 : 0) << "," << (tn ? tn->position.x : -1) << "," << (tn ? tn->position.y : -1) << ","
                  << (v->mode == VMode::Return ? 1 : 0) << "," << (v->mode == VMode::Return ? v->target_id : -1) << "]";
                first = false;
            }
            o << "],\"units\":[";
            first = true;
            for (int id : s.units.order) {
                const Unit* u = s.units.get(id);
                if (!u || u->hp <= 0) continue;
                o << (first ? "" : ",") << "[\"" << u->kind << "\"," << u->position.x << "," << u->position.y << "," << u->owner << ",\"" << u->mode
                  << "\"," << u->passengers.size() << "," << (u->has_sail ? 1 : 0) << "," << u->sail_to.x << "," << u->sail_to.y << "]";  // v11: mode, passengers, sail
                first = false;
            }
            o << "]}";
        };
        double end = ats.empty() ? 0 : *std::max_element(ats.begin(), ats.end());
        if (!ats.empty() && ats[0] <= 0) {
            dump(sim);
            next = 1;
        }
        sim.run_until(end, [&](Simulation& s) {
            pol.update(s);
            while (next < ats.size() && s.time + 1e-9 >= ats[next]) {
                dump(s);
                ++next;
            }
        }, true);
        while (next < ats.size()) {
            dump(sim);
            ++next;
        }
        o << "],\"landings\":[";
        for (size_t i = 0; i < pol.landing_log.size(); ++i) {
            const auto& l = pol.landing_log[i];
            o << (i ? "," : "") << "{\"kind\":" << l.kind << ",\"t\":" << l.t << ",\"passed\":" << l.passed << ",\"sampled\":" << l.sampled << ",\"trees\":" << l.trees
              << ",\"gold\":" << l.gold << ",\"stone\":" << l.stone << "}";
        }
        o << "]}\n";
        return 0;
    }
    if (cmd == "macroeval" && !ac_ckpt_spec.empty()) {
        // v5: actor-critic learning curve. Trains on the split's train tasks and evaluates the greedy
        // actor on the test tasks after each checkpoint (episode counts, e.g. 0,48,96,192,384).
        MacroEnv::gen_map_size = 120;
        std::vector<Task> train = split_tasks(split, true), test = split_tasks(split, false);
        std::string cm = civs_mode.empty() ? civ : civs_mode;
        unsigned split_seed = split.rfind("rand:", 0) == 0 ? static_cast<unsigned>(std::stoul(split.substr(5))) : 1u;
        assign_civs(train, cm, split_seed);
        assign_civs(test, cm, split_seed + 1000);
        if (g_fast_test) {
            std::vector<Task> keep;
            for (auto& t : test) {
                bool slow = std::find_if(std::begin(SLOW_MAPS), std::end(SLOW_MAPS), [&](const char* m) { return t.map == m; }) != std::end(SLOW_MAPS);
                if (!slow) keep.push_back(t);
            }
            test = keep;
        }
        if (!tasks_spec.empty()) test = parse_tasks(tasks_spec);  // v5: explicit test tasks (map@seed:civ)
        double horizon = seconds_set ? seconds : 3600;
        std::vector<double> micro;
        if (!vector_path.empty()) {
            micro.resize(NCOORD);
            if (!read_vector_file(vector_path, micro.data())) throw std::runtime_error("cannot read " + vector_path);
        }
        const double* mp = micro.empty() ? nullptr : micro.data();
        std::vector<int> ck;
        {
            std::stringstream ss(ac_ckpt_spec);
            std::string a;
            while (std::getline(ss, a, ',')) ck.push_back(std::stoi(a));
        }
        AcModel m = new_ac(train[0], 2.0);
        std::vector<double> curve;
        double train_wall = 0;
        int done = 0;
        bool failed = false;
        std::ofstream o(events_path.empty() ? "/dev/stdout" : events_path);
        o << std::setprecision(10) << "{\"engine\":\"aoe2_cpp\",\"split\":\"" << split << "\",\"micro\":\"" << vector_path << "\",\"ac_lr\":" << g_ac_lr
          << ",\"horizon\":" << horizon << ",\"checkpoints\":[";
        for (size_t ci = 0; ci < ck.size(); ++ci) {
            auto ta = std::chrono::steady_clock::now();
            if (ck[ci] > done) train_ac_more(m, train, done, ck[ci], horizon, mp, &curve);
            train_wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
            done = std::max(done, ck[ci]);
            auto te = std::chrono::steady_clock::now();
            auto res = eval_macro(test, "ac", mp, &m, horizon);
            double ew = std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
            double wsum = 0;
            for (double x : m.W) wsum += x * x;
            if (!ac_out_path.empty()) save_ac(m, ac_out_path + ".ep" + std::to_string(done) + ".json");
            o << (ci ? "," : "") << "{\"episodes\":" << done << ",\"train_wall_s\":" << train_wall << ",\"eval_wall_s\":" << ew
              << ",\"beta\":" << m.beta << ",\"w_norm\":" << std::sqrt(wsum) << ",\"games\":[";
            for (size_t t = 0; t < test.size(); ++t) { if (t) o << ","; failed |= !json_game(o, test[t], res[t]); }
            o << "]}" << std::flush;
            std::cerr << "checkpoint " << done << " train_wall " << train_wall << " eval " << ew << "\n";
        }
        o << "],\"train_curve\":[";
        for (size_t i = 0; i < curve.size(); ++i) o << (i ? "," : "") << curve[i];
        o << "]}\n";
        o.close();
        return failed || !o ? 1 : 0;
    }
    if (cmd == "leafdecisioncheck") {
        const auto tasks = parse_tasks(tasks_spec);
        if (tasks.size() != 1 || tasks[0].map.find('#') == std::string::npos ||
            leaf_model_path.empty() || time_model_path.empty()) {
            std::cerr << "leafdecisioncheck requires one editor map and both model files\n";
            return 1;
        }
        const double horizon = seconds_set ? seconds : 7200;
        try {
            load_completion_leaf(leaf_model_path, horizon);
            load_time_leaf(time_model_path, horizon);
            default_civ() = tasks[0].civ;
            MacroEnv::gen_map_size = 120;
            MacroEnv env(tasks[0].seed, horizon, 0.5, false, MECH, tasks[0].map, 1);
            env.enable_wonder(horizon);
            env.step(env.prior_index());
            const auto probability = scored_completion_rollout(env, 1);
            const auto completion_time = scored_time_rollout(env, 1);
            const auto legal = env.legal_indices();
            if (!std::isfinite(probability.value) || probability.value < 0 || probability.value > 1 ||
                !std::isfinite(completion_time.value) || completion_time.value > 0 ||
                std::find(legal.begin(), legal.end(), probability.action) == legal.end() ||
                std::find(legal.begin(), legal.end(), completion_time.action) == legal.end())
                throw std::runtime_error("model produced an invalid action or score");
            std::cout << std::setprecision(17) << "{\"map\":\"" << tasks[0].map
                      << "\",\"game_time\":" << env.sim.time << ",\"legal_actions\":" << legal.size()
                      << ",\"completion_action\":" << probability.action << ",\"completion_score\":" << probability.value
                      << ",\"time_action\":" << completion_time.action << ",\"time_score\":" << completion_time.value << "}\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "leafdecisioncheck failed: " << error.what() << "\n";
            return 1;
        }
    }
    if (cmd == "leafcheck") {
        const auto tasks = parse_tasks(tasks_spec);
        if (tasks.size() != 1) {
            std::cerr << "leafcheck requires exactly one --tasks entry\n";
            return 1;
        }
        const Task& task = tasks.front();
        default_civ() = task.civ;
        MacroEnv::gen_map_size = 120;
        MacroEnv env(task.seed, 120, 0.5, false, MECH, task.map == "gen" ? "" : task.map, 1);
        env.enable_wonder(120);
        env.step(env.prior_index());
        const auto features = completion_leaf_features(env);
        std::ofstream o(events_path.empty() ? "/dev/stdout" : events_path);
        o << std::setprecision(17) << "{\"features\":[";
        for (size_t i = 0; i < features.size(); ++i) o << (i ? "," : "") << features[i];
        o << "],\"snapshot\":";
        snapshot_json(o, env.sim);
        o << "}\n";
        o.close();
        return o ? 0 : 1;
    }
    if (cmd == "macroeval") {
        // macroeval --split rand:K --method prior,rollout_one,mcts,ac,acmcts [--micro FILE] [--episodes N] [--sims N]
        //           [--checklist-nudge on|off] [--prior-bonus-init B]
        //           [--fast-test] --out FILE.json [--ac-out FILE.json]
        MacroEnv::gen_map_size = 120;
        std::vector<Task> train = split_tasks(split, true), test = split_tasks(split, false);
        std::string cm = civs_mode.empty() ? civ : civs_mode;
        unsigned split_seed = split.rfind("rand:", 0) == 0 ? static_cast<unsigned>(std::stoul(split.substr(5))) : 1u;
        assign_civs(train, cm, split_seed);
        assign_civs(test, cm, split_seed + 1000);
        if (g_fast_test) {
            std::vector<Task> keep;
            for (auto& t : test) {
                bool slow = std::find_if(std::begin(SLOW_MAPS), std::end(SLOW_MAPS), [&](const char* m) { return t.map == m; }) != std::end(SLOW_MAPS);
                if (!slow) keep.push_back(t);
            }
            test = keep;
        }
        if (!tasks_spec.empty()) test = parse_tasks(tasks_spec);  // v5: explicit test tasks (map@seed:civ)
        if (!train_spec.empty()) train = parse_tasks(train_spec);
        double horizon = seconds_set ? seconds : 3600;
        g_mcts_sims = sims;
        if (!g_checklist_nudge) {
            if (macro_prior_bonus_set && macro_prior_bonus != 0.0) {
                std::cerr << "--checklist-nudge off sets the actor's starting bonus to 0; drop --prior-bonus-init or set it to 0\n";
                return 1;
            }
            macro_prior_bonus = 0.0;
        }
        if (!(mcts_c > 0) || !(lookahead > 0) || depth < 1 || !(interval > 0) || sims < 0) {
            std::cerr << "--mcts-c, --lookahead and --interval must be positive, --depth at least 1, --sims not negative\n";
            return 1;
        }
        g_mcts_c = mcts_c;
        if (lookahead_set) g_mcts_lookahead = lookahead;
        if (depth_set) g_mcts_depth = depth;
        if (interval_set) g_macro_interval = interval;
        if (g_successor_samples < 1 || g_sample_depth < 1) {
            std::cerr << "--successor-samples and --sample-depth must be positive\n";
            return 1;
        }
        std::vector<double> micro;
        if (!vector_path.empty()) {
            micro.resize(NCOORD);
            if (!read_vector_file(vector_path, micro.data())) throw std::runtime_error("cannot read " + vector_path);
        }
        const double* mp = micro.empty() ? nullptr : micro.data();
        std::vector<std::string> algos;
        {
            std::stringstream ss(search_method == "all" ? std::string("prior,mcts,ac,acmcts") : search_method);
            std::string a;
            while (std::getline(ss, a, ',')) algos.push_back(a);
        }
        const bool learned_leaf = std::find(algos.begin(), algos.end(), "rollout_completion") != algos.end() ||
                                  std::find(algos.begin(), algos.end(), "rollout_time") != algos.end();
        const bool train_actor = ac_in_path.empty() &&
            (std::find(algos.begin(), algos.end(), "ac") != algos.end() ||
             std::find(algos.begin(), algos.end(), "acmcts") != algos.end());
        auto editor_only = [](const std::vector<Task>& tasks) {
            return !tasks.empty() && std::all_of(tasks.begin(), tasks.end(), [](const Task& t) {
                return t.map.find('#') != std::string::npos && named_map_key(t.map);
            });
        };
        if (learned_leaf && (!editor_only(test) || (train_actor && !editor_only(train)))) {
            std::cerr << "learned-leaf experiments require explicit editor maps in --tasks";
            if (train_actor) std::cerr << " and --train";
            std::cerr << "\n";
            return 1;
        }
        if (std::find(algos.begin(), algos.end(), "rollout_completion") != algos.end()) {
            if (leaf_model_path.empty()) {
                std::cerr << "rollout_completion requires --leaf-model\n";
                return 1;
            }
            try {
                load_completion_leaf(leaf_model_path, horizon);
            } catch (const std::exception& error) {
                std::cerr << "Invalid completion model: " << error.what() << '\n';
                return 1;
            }
        }
        if (std::find(algos.begin(), algos.end(), "rollout_time") != algos.end()) {
            if (time_model_path.empty()) {
                std::cerr << "rollout_time requires --time-model\n";
                return 1;
            }
            try {
                load_time_leaf(time_model_path, horizon);
            } catch (const std::exception& error) {
                std::cerr << "Invalid completion time model: " << error.what() << '\n';
                return 1;
            }
        }
        AcModel ac;
        std::vector<double> curve;
        bool need_ac = std::find(algos.begin(), algos.end(), "ac") != algos.end() || std::find(algos.begin(), algos.end(), "acmcts") != algos.end();
        double ac_wall = 0;
        if (!ac_in_path.empty()) {
            if (!need_ac || !ac_out_path.empty()) {
                std::cerr << "--ac-in requires ac or acmcts and cannot be combined with --ac-out\n";
                return 1;
            }
            const AcModel expected = new_ac(test.at(0), 0);
            if (!load_ac(ac_in_path, ac, true) || ac.A != expected.A || ac.F != expected.F) {
                std::cerr << "Actor checkpoint does not match the current action or feature schema\n";
                return 1;
            }
        } else if (need_ac) {
            auto ta = std::chrono::steady_clock::now();
            ac = train_ac(train, episodes, horizon, mp, macro_prior_bonus, &curve);
            ac_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
            if (ledger_refused_in_training) {
                std::cerr << "macroeval: the game ledger refused actor training episodes (train game cap)\n";
                return 1;
            }
            if (!ac_out_path.empty()) save_ac(ac, ac_out_path);
        }
        std::ofstream o(events_path.empty() ? "/dev/stdout" : events_path);
        o << std::setprecision(10) << "{\"engine\":\"aoe2_cpp\",\"split\":\"" << split << "\",\"micro\":\"" << vector_path << "\",\"sims\":" << sims
          << ",\"reach\":\"" << (g_play_legacy ? "legacy" : "fixed") << "\",\"horizon\":" << horizon
          << ",\"checklist_nudge\":\"" << (g_checklist_nudge ? "on" : "off") << "\",\"mcts_prior_first\":" << (g_checklist_nudge ? "true" : "false")
          << ",\"ac_prior_bonus_init\":";
        if (need_ac && ac_in_path.empty()) o << macro_prior_bonus;
        else o << "null";
        o
          << ",\"successor_samples\":" << g_successor_samples << ",\"sample_depth\":" << g_sample_depth
          << ",\"actor_reward\":\"" << g_actor_reward << "\""
          << ",\"ac_episodes\":" << (need_ac && ac_in_path.empty() ? episodes : 0) << ",\"ac_train_wall_s\":" << ac_wall << ",\"ac_curve\":[";
        for (size_t i = 0; i < curve.size(); ++i) o << (i ? "," : "") << curve[i];
        o << "],\"train_tasks\":[";
        for (size_t t = 0; t < train.size(); ++t) o << (t ? "," : "") << "\"" << train[t].map << "@" << train[t].seed << ":" << train[t].civ << "\"";
        o << "],\"algos\":{";
        bool failed = false;
        for (size_t ai = 0; ai < algos.size(); ++ai) {
            auto ta = std::chrono::steady_clock::now();
            auto res = eval_macro(test, algos[ai], mp, need_ac ? &ac : nullptr, horizon);
            double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
            std::cerr << algos[ai] << " done in " << w << " s\n";
            o << (ai ? "," : "") << "\"" << algos[ai] << "\":{\"wall_s\":" << w << ",\"games\":[";
            for (size_t t = 0; t < test.size(); ++t) { if (t) o << ","; failed |= !json_game(o, test[t], res[t]); }
            o << "]}";
        }
        o << "}}\n";
        o.close();
        return failed || !o ? 1 : 0;
    }
    if (cmd == "transfer" || cmd == "playtasks") {
        std::vector<Task> train = train_spec.empty() ? split_tasks(split, true) : parse_tasks(train_spec);
        std::vector<Task> test = test_spec.empty() ? (train_spec.empty() ? split_tasks(split, false) : std::vector<Task>{})
                                                   : parse_tasks(test_spec);
        double horizon = seconds_set ? seconds : 3600;
        std::string cm = civs_mode.empty() ? civ : civs_mode;
        unsigned split_seed = split.rfind("rand:", 0) == 0 ? static_cast<unsigned>(std::stoul(split.substr(5))) : 1u;
        assign_civs(train, cm, split_seed);
        assign_civs(test, cm, split_seed + 1000);
        if (cmd == "transfer") {
            return run_transfer(search_method == "all" ? "hill" : search_method, coords, train, test, horizon,
                                budget, static_cast<unsigned>(rng_seed ? rng_seed : 7100), events_path);
        }
        // playtasks: play one vector (start vector, or --vector FILE with 101 numbers) on train+test tasks.
        Vec x;
        start_vector(x.data());
        if (!vector_path.empty() && !read_vector_file(vector_path, x.data()))
            throw std::runtime_error("cannot read " + vector_path);
        std::vector<Task> all = train;
        all.insert(all.end(), test.begin(), test.end());
        std::vector<Vec> one{x};
        auto res = eval_batch(one, all, horizon);
        std::ostream* o = &std::cout;
        std::ofstream f;
        if (!events_path.empty()) { f.open(events_path); o = &f; }
        *o << std::setprecision(10) << "{\"engine\":\"aoe2_cpp\",\"civ\":\"" << civ << "\",\"horizon\":" << horizon << ",\"games\":[";
        bool failed = false;
        for (size_t t = 0; t < all.size(); ++t) {
            if (t) *o << ',';
            failed |= !json_game(*o, all[t], res[0][t]);
        }
        *o << "]}\n";
        if (f.is_open()) f.close();
        else if (o == &std::cout) o->flush();
        return failed || !*o ? 1 : 0;
    }
    if (cmd == "prior") {
        MacroEnv env(seed, seconds, tick, legacy != 0, MECH, map_name, players);
        if (wonder_mode) env.enable_wonder(seconds);
        env.run_prior(seconds);
        print_summary(env.sim);
        const TrainingUtility score = training_utility(env.sim, env.horizon, env.play_to_wonder);
        std::cout << "utility_definition scaled_sum_v1\n"
                  << "utility_age " << score.age << "\n"
                  << "utility_exploration " << score.exploration << "\n"
                  << "utility_military " << score.military << "\n"
                  << "utility_economy " << score.economy << "\n"
                  << "utility_technology " << score.technology << "\n"
                  << "utility_society " << score.society << "\n"
                  << "utility_total " << score.total() << "\n"
                  << "episode_return " << env.ret << "\n";
        if (!events_path.empty()) {
            std::ofstream out(events_path);
            out << event_blob(env.sim);
        }
    } else if (cmd == "wonder") {
        // boom_30 with feudal_villager_count clipped from 0 to the search-box edge 14.
        // That is experiments.start_vector. vec_to_policy leaves fish_on_water false.
        Simulation sim(seed, tick, 120, 1, "none", -1, true, legacy != 0, MECH, map_name);
        sim.victory_mode = "wonder_race";
        Policy pol = Policy::boom_rule();
        pol.feudal_villager_count = 14;
        sim.run_until(seconds, [&](Simulation& s) { pol.update(s); }, true);
        print_summary(sim);
        double wonder = event_time(sim, "wonder_completed", "");
        std::cout << "wonder ";
        if (wonder < 0) std::cout << "none\n";
        else std::cout << wonder << "\n";
        if (sim.imperial_snap.set) {
            std::cout << std::setprecision(17);
            std::cout << "imperial_snapshot " << sim.imperial_snap.time
                      << " food " << sim.imperial_snap.gathered[0]
                      << " wood " << sim.imperial_snap.gathered[1]
                      << " gold " << sim.imperial_snap.gathered[2]
                      << " stone " << sim.imperial_snap.gathered[3]
                      << " villagers " << sim.imperial_snap.villagers
                      << " explored " << sim.imperial_snap.explored
                      << " buildings " << sim.imperial_snap.buildings << "\n";
        } else {
            std::cout << "imperial_snapshot none\n";
        }
        if (!events_path.empty()) {
            auto t1 = std::chrono::steady_clock::now();
            write_wonder_json(events_path, sim, seconds, std::chrono::duration<double>(t1 - t0).count());
        }
    } else if (cmd == "boom") {
        Simulation sim(seed, tick, 120, players, "none", -1, true, legacy != 0, MECH, map_name);
        if (wonder_mode) sim.victory_mode = "wonder_race";
        Policy pol = Policy::boom_rule();
        Policy other = Policy::boom_rule();
        other.player = 2;
        std::vector<Policy> rest;
        for (int pid = 3; pid <= players; ++pid) {
            rest.push_back(Policy::boom_rule());
            rest.back().player = pid;
        }
        sim.run_until(seconds, [&](Simulation& s) {
            pol.update(s);
            if (players >= 2) other.update(s);
            for (Policy& extra : rest) extra.update(s);
        }, wonder_mode != 0);
        print_summary(sim);
        if (!events_path.empty()) {
            std::ofstream out(events_path);
            out << event_blob(sim);
        }
    } else if (cmd == "mapcheck") {
        if (map_name.empty()) {
            usage();
            return 2;
        }
        try {
            Json mech = load_json_file(MECH);
            WorldMap named = generate_named(map_name, players, mech, 120);
            int water_n = 0;
            for (uint8_t cell : named.water) water_n += cell ? 1 : 0;
            std::cout << "map " << map_name << "\n";
            std::cout << "water " << water_n << "\n";
            std::cout << "resources " << named.resources.order.size() << "\n";
            std::cout << "buildings " << named.buildings.order.size() << "\n";
            std::cout << "start " << static_cast<int>(named.start1.x) << " " << static_cast<int>(named.start1.y) << "\n";
            std::cout << "fingerprint " << named_map_fingerprint(named) << "\n";
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << ex.what() << "\n";
            return 1;
        }
    } else if (cmd == "wondersearch") {
        const int seeds[1] = {seed};
        double horizon = seconds_set ? seconds : 3600;
        if (eval_only) {
            if (search_method != "hill" && search_method != "cem" && search_method != "fd" &&
                search_method != "regression" && search_method != "restricted") {
                std::cerr << "wondersearch --eval needs --method hill|cem|fd|regression|restricted\n";
                return 2;
            }
            std::cout << "method " << search_method << "\n";
            eval_start_sheet(seed, horizon);
        } else {
        auto one = [&](const std::string& name) {
            if (name == "hill") run_wonder_hill(seeds, 1, horizon);
            else if (name == "cem") run_wonder_cem(seeds, 1, horizon);
            else if (name == "fd" || name == "regression" || name == "restricted")
                run_wonder_build(name.c_str(), seeds, 1, horizon);
            else throw std::runtime_error("method");
        };
        if (search_method == "all") {
            one("fd");
            one("regression");
            one("restricted");
            one("hill");
            one("cem");
        } else {
            one(search_method);
        }
        }
    } else if (cmd == "mcts") {
        MacroEnv env(seed, seconds, tick, legacy != 0, MECH, map_name, players);
        if (wonder_mode) env.enable_wonder(seconds);
        env.interval = interval;
        Mcts search(sims, static_cast<uint32_t>(rng_seed));
        search.lookahead = lookahead;
        search.max_depth = depth;
        int decisions = 0;
        while (!env.done && env.sim.time + 1e-9 < seconds) {
            int action = search.choose(env);
            env.step(action);
            ++decisions;
        }
        print_summary(env.sim);
        std::cout << "decisions " << decisions << "\n";
        std::cout << "sims " << sims << "\n";
    } else if (cmd == "trace") {
        MacroEnv env(seed, seconds, tick, legacy != 0, MECH);
        std::cout << std::setprecision(17);
        for (int step = 0; step < 4 && !env.done && env.sim.time + 1e-9 < seconds; ++step) {
            std::cout << "t " << env.sim.time << "\n";
            std::cout << "prior " << macro_action_names()[env.prior_index()] << "\n";
            std::cout << "legal";
            for (int i : env.legal_indices()) std::cout << " " << macro_action_names()[i];
            std::cout << "\nphi";
            for (double x : macro_features(env)) std::cout << " " << x;
            std::cout << "\n";
            env.step(env.prior_index());
        }
        return 0;
    } else if (cmd == "legal") {
        MacroEnv env(seed, seconds, tick, legacy != 0, MECH);
        std::cout << "actions " << macro_action_names().size() << "\n";
        std::cout << "features " << macro_features(env).size() << "\n";
        std::cout << "prior " << macro_action_names()[env.prior_index()] << "\n";
        for (int i : env.legal_indices()) std::cout << macro_action_names()[i] << "\n";
        std::cout << "phi";
        for (double x : macro_features(env)) std::cout << " " << x;
        std::cout << "\n";
        return 0;
    } else if (cmd == "draws") {
        PyRandom cem_rng(seed);
        double mu[4] = {6, 10, 16, 22};
        std::cout << "cem";
        for (int i = 0; i < 8; ++i) {
            std::cout << "\n";
            for (int k = 0; k < 4; ++k) {
                int v = std::max(0, (int)py_round_int(mu[k] + cem_rng.gauss(0.0, 2.0)));
                std::cout << (k ? " " : "") << v;
            }
        }
        std::cout << "\n";
        MacroEnv env(seed, seconds, tick, legacy != 0, MECH);
        std::vector<int> untried = env.legal_indices();
        PyRandom shuf(static_cast<long long>(rng_seed));
        shuf.shuffle(untried);
        int prior = env.prior_index();
        auto it = std::find(untried.begin(), untried.end(), prior);
        if (it != untried.end()) {
            untried.erase(it);
            untried.insert(untried.begin(), prior);
        }
        std::cout << "untried";
        for (int i : untried) std::cout << " " << i;
        std::cout << "\n";
        std::vector<int> acts;
        run_ac(seed, seconds, tick, legacy, &acts);
        std::cout << "ac";
        for (int a : acts) std::cout << " " << a;
        std::cout << "\n";
        return 0;
    } else if (cmd == "hill") {
        if (eval_only) {
            if (!wonder_mode) {
                std::cerr << "hill --eval needs --wonder\n";
                return 2;
            }
            std::cout << "method hill\n";
            eval_start_sheet(seed, seconds);
        } else if (wonder_mode) {
            const int seeds[1] = {seed};
            run_wonder_hill(seeds, 1, seconds);
        } else {
            run_hill(seed, seconds, tick, legacy);
        }
    } else if (cmd == "cem") {
        if (eval_only) {
            if (!wonder_mode) {
                std::cerr << "cem --eval needs --wonder\n";
                return 2;
            }
            std::cout << "method cem\n";
            eval_start_sheet(seed, seconds);
        } else if (wonder_mode) {
            const int seeds[1] = {seed};
            run_wonder_cem(seeds, 1, seconds);
        } else {
            run_cem(seed, seconds, tick, legacy);
        }
    } else if (cmd == "ac") {
        run_ac(seed, seconds, tick, legacy, nullptr, wonder_mode != 0, episodes);
    } else if (cmd == "pg") {
        static const char* kOk[] = {"full_return", "reward_to_go", "baseline", "natural", "trpo", "ppo", "restricted_actor"};
        bool known = false;
        for (const char* name : kOk)
            if (search_method == name) known = true;
        if (!known) {
            std::cerr << "pg needs --method full_return|reward_to_go|baseline|natural|trpo|ppo|restricted_actor\n";
            return 2;
        }
        run_one_policy_gradient(search_method, seed, seconds, tick, legacy != 0, map_name, MECH, players);
    } else if (cmd == "rl") {
        static const char* kOk[] = {"ml_full",           "ml_randomized", "prioritized_sweeping", "rmax",
                                    "bayesian_mdp",      "bayes_adaptive", "posterior_sampling",   "q_learning",
                                    "sarsa",             "sarsa_lambda",   "reward_shaping",       "gradient_q",
                                    "replay_q", "prioritized_replay_q", "dyna_q"};
        bool known = false;
        for (const char* name : kOk)
            if (search_method == name) known = true;
        if (!known) {
            std::cerr << "rl needs --method ml_full|ml_randomized|prioritized_sweeping|rmax|bayesian_mdp|bayes_adaptive|posterior_sampling|q_learning|sarsa|sarsa_lambda|reward_shaping|gradient_q|replay_q|prioritized_replay_q|dyna_q\n";
            return 2;
        }
        run_chapter_method(search_method, seed, seconds, tick, legacy != 0, map_name, MECH, players);
    } else if (cmd == "online") {
        run_online_method(search_method, seed, seconds, tick, legacy != 0, map_name, players);
    } else if (cmd == "sha-selftest") {
        std::string h = sha256("abc");
        std::cout << h << "\n";
        return h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" ? 0 : 1;
    } else {
        usage();
        return 2;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "wall_s " << std::chrono::duration<double>(t1 - t0).count() << "\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run_with_ledger(argc, argv);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
