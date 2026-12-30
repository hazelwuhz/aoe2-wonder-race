// C++ port of Python analysis/rl_suite.py
// Algorithms: q_tab, sarsa_lin, q_lin, mc_lin, fqi_trees, lspi, ac, ac_gae, ac_shaped, ac_dirichlet

#include "rl_train.hpp"
#include "action_trace.hpp"
#include "checked_workers.hpp"
#include "game_ledger.hpp"
#include "scoring_mode.hpp"
#include "json.hpp"
#include "policy.hpp"
#include "prior_override.hpp"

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
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// LAPACK (Accelerate framework on macOS / system LAPACK on Linux) — for LSPI 1809×1809 solve
#if defined(AOE2_HAS_LAPACK)
extern "C" {
    void dgesv_(int* n, int* nrhs, double* a, int* lda, int* ipiv, double* b, int* ldb, int* info);
}
#else
static void dgesv_(int* n_ptr, int* nrhs_ptr, double* a, int* lda_ptr, int* ipiv, double* b, int* ldb_ptr, int* info) {
    const int n = *n_ptr, nrhs = *nrhs_ptr, lda = *lda_ptr, ldb = *ldb_ptr;
    *info = 0;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double max_abs = std::abs(a[(size_t)k * lda + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::abs(a[(size_t)k * lda + i]);
            if (v > max_abs) { max_abs = v; piv = i; }
        }
        ipiv[k] = piv + 1;
        if (!(max_abs > 0.0) || !std::isfinite(max_abs)) { *info = k + 1; return; }
        if (piv != k) {
            for (int col = k; col < n; ++col)
                std::swap(a[(size_t)col * lda + k], a[(size_t)col * lda + piv]);
            for (int rhs = 0; rhs < nrhs; ++rhs)
                std::swap(b[(size_t)rhs * ldb + k], b[(size_t)rhs * ldb + piv]);
        }
        const double diag = a[(size_t)k * lda + k];
        for (int i = k + 1; i < n; ++i) {
            a[(size_t)k * lda + i] /= diag;
            const double mult = a[(size_t)k * lda + i];
            if (mult == 0.0) continue;
            for (int col = k + 1; col < n; ++col)
                a[(size_t)col * lda + i] -= mult * a[(size_t)col * lda + k];
            for (int rhs = 0; rhs < nrhs; ++rhs)
                b[(size_t)rhs * ldb + i] -= mult * b[(size_t)rhs * ldb + k];
        }
    }
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int k = n - 1; k >= 0; --k) {
            double s = b[(size_t)rhs * ldb + k];
            for (int col = k + 1; col < n; ++col)
                s -= a[(size_t)col * lda + k] * b[(size_t)rhs * ldb + col];
            b[(size_t)rhs * ldb + k] = s / a[(size_t)k * lda + k];
        }
    }
}
#endif

using namespace aoe;

// --------------------------------------------------------------------- minimal JSON builder
struct JV {
    enum Type { Null, Bool, Int, Dbl, Str, Arr, Obj } type = Null;
    bool b_ = false;
    long long i_ = 0;
    double d_ = 0;
    std::string s_;
    std::vector<JV> arr_;
    std::vector<std::pair<std::string, JV>> obj_;

    JV() = default;
    JV(std::nullptr_t) : type(Null) {}
    explicit JV(bool v) : type(Bool), b_(v) {}
    JV(int v) : type(Int), i_(v) {}
    JV(long long v) : type(Int), i_(v) {}
    JV(double v) : type(Dbl), d_(v) {}
    JV(const std::string& v) : type(Str), s_(v) {}
    JV(const char* v) : type(Str), s_(v) {}

    static JV array() { JV j; j.type = Arr; return j; }

    JV& operator[](const std::string& k) {
        type = Obj;
        for (auto& kv : obj_) if (kv.first == k) return kv.second;
        obj_.push_back({k, JV()});
        return obj_.back().second;
    }
    const JV& operator[](size_t idx) const { return arr_.at(idx); }

    void push_back(const JV& v) { type = Arr; arr_.push_back(v); }
    size_t size() const { return type == Arr ? arr_.size() : obj_.size(); }

    std::string dump(int indent = -1, int depth = 0) const {
        std::ostringstream o;
        dump_to(o, indent, depth);
        return o.str();
    }

private:
    void dump_to(std::ostringstream& o, int indent, int depth) const {
        auto nl  = [&]() { if (indent >= 0) o << '\n'; };
        auto pad = [&](int d) { if (indent >= 0) o << std::string(d * indent, ' '); };
        switch (type) {
        case Null: o << "null"; break;
        case Bool: o << (b_ ? "true" : "false"); break;
        case Int:  o << i_; break;
        case Dbl: {
            if (!std::isfinite(d_)) { o << "null"; break; }
            std::ostringstream tmp;
            tmp << std::setprecision(10) << d_;
            std::string s = tmp.str();
            o << s;
            break;
        }
        case Str: {
            o << '"';
            for (char c : s_) {
                if (c == '"')       o << "\\\"";
                else if (c == '\\') o << "\\\\";
                else if (c == '\n') o << "\\n";
                else                o << c;
            }
            o << '"';
            break;
        }
        case Arr:
            if (arr_.empty()) { o << "[]"; break; }
            o << '['; nl();
            for (size_t j = 0; j < arr_.size(); j++) {
                pad(depth + 1);
                arr_[j].dump_to(o, indent, depth + 1);
                if (j + 1 < arr_.size()) o << ',';
                nl();
            }
            pad(depth); o << ']';
            break;
        case Obj:
            if (obj_.empty()) { o << "{}"; break; }
            o << '{'; nl();
            for (size_t j = 0; j < obj_.size(); j++) {
                pad(depth + 1);
                o << '"' << obj_[j].first << '"';
                o << ':';
                if (indent >= 0) o << ' ';
                obj_[j].second.dump_to(o, indent, depth + 1);
                if (j + 1 < obj_.size()) o << ',';
                nl();
            }
            pad(depth); o << '}';
            break;
        }
    }
};

namespace rl {

// --------------------------------------------------------------------- constants
static std::string observation_version = "v1";
static bool trace_inputs = false;
// --checklist-nudge off removes the checklist's head start: softmax actors
// start with no logit bonus on the checklist action, and value methods break
// score ties uniformly instead of in the checklist's favour. Default on.
static bool checklist_nudge = true;
// Override counts summed over every training episode of this run.
static std::mutex training_prior_mutex;
static PriorOverrideCounts training_prior_counts;
static std::vector<const char*> feature_names = macro_observation_names("v1");
static std::vector<double> feature_scales = macro_observation_scales("v1");
static int feature_count = static_cast<int>(feature_names.size());
static double H = 3600.0;  // horizon (seconds)

static void select_observation_schema(const std::string& version) {
    observation_version = version;
    feature_names = macro_observation_names(version);
    feature_scales = macro_observation_scales(version);
    feature_count = static_cast<int>(feature_names.size());
}

static std::vector<double> observation(MacroEnv& env) {
    auto values = macro_observation(env, observation_version);
    if (static_cast<int>(values.size()) != feature_count)
        throw std::runtime_error("observation width does not match " + observation_version);
    return values;
}
static int              A  = 59;      // set from macro_action_names().size() at startup
static constexpr int    S  = 672;     // agg state space: 4×7×2×6×2
static const char* k_mech = AOE2_REVISED_DIR "/data/mechanics.json";

// --------------------------------------------------------------------- types
struct Task {
    std::string map, civ;
    int seed = 0;
};

struct Step {
    std::vector<double> phi;
    std::vector<int>    legal;
    int prior_action = 0;
    int action = 0;
    double reward = 0;
    double time = 0;
    bool has_trace = false;
    ActionDecisionTrace trace;
};

struct EpResult {
    double wonder      = -1;
    int    age         = 0;
    double wonder_prog = 0;
    double tc_placed_at = -1;
    double tc_done_at   = -1;
    double age_at[3]    = {-1, -1, -1};
    int    villagers    = 0;
    double stock[4]    = {};
    double gathered[4] = {};   // total deposited (food, wood, gold, stone)
    int    techs       = 0;    // number of technologies researched
    double map_explored = 0;   // fraction of map tiles explored [0,1]
    int    villager_deaths = 0;
    int    n_buildings = 0;    // player-owned buildings at game end
    JV telemetry;
    // Villager mode time fractions (summed over all player-1 villagers, then normalized)
    double vtime_gather  = 0;
    double vtime_walk_res = 0;
    double vtime_build   = 0;
    double vtime_walk_build = 0;
    double vtime_return  = 0;
    double vtime_idle    = 0;
    // Action frequency: count[a] = times action a was chosen this episode
    std::vector<int> action_counts;
    // Departures from the hand-written checklist (see prior_override.hpp).
    PriorOverrideCounts prior_counts;
    // count[a] = overrides where action a was chosen instead of the checklist's.
    std::vector<int> override_action_counts;
    double fitness_val = 0;
    double wall_s      = 0;
};

// Policy type enum
enum class PolicyType { Prior, Random, QTab, QLin, QTrees, Softmax };

struct ExtraTreesModel;  // forward

struct Params {
    std::vector<double>  Q;      // q_tab:  S*A
    std::vector<double>  W;      // lin/ac: A*feature_count
    std::vector<double>  w;      // ac critic: feature_count
    double               beta = 0.0;
    bool                 greedy = false;
    ExtraTreesModel*     trees  = nullptr;
};

// --------------------------------------------------------------------- agg_state
static int agg_state(const std::vector<double>& phi) {
    int age = 0;
    for (int i = 1; i < 4; i++) if (phi[7+i] > phi[7+age]) age = i;
    int vil   = std::min(6, static_cast<int>(phi[5] * 60) / 10);
    int tbin  = std::min(5, static_cast<int>(phi[11] * 6.0));
    double food = phi[1] * 500.0, gold = phi[3] * 500.0;
    int afford = 0;
    if      (age == 0) afford = (food >= 500) ? 1 : 0;
    else if (age == 1) afford = (food >= 800 && gold >= 200) ? 1 : 0;
    else if (age == 2) afford = (food >= 1000 && gold >= 800) ? 1 : 0;
    int idle = (phi[25] > 0.0) ? 1 : 0;
    return (((age * 7 + vil) * 2 + afford) * 6 + tbin) * 2 + idle;
}

// --------------------------------------------------------------------- fitness
static double compute_fitness(const EpResult& r) {
    if (r.wonder >= 0) return 1.0 + (H - r.wonder) / H;
    int    st   = r.age;
    double food = r.stock[0], wood = r.stock[1], gold = r.stock[2], stone = r.stock[3];
    auto   have = [](double v, double need) { return std::min(v, need); };
    double frac = 0;
    if      (st == 0) frac = have(food, 500) / 500.0;
    else if (st == 1) frac = (have(food, 800) + have(gold, 200)) / 1000.0;
    else if (st == 2) frac = (have(food, 1000) + have(gold, 800)) / 1800.0;
    else              frac = 0.5 * (have(wood, 1000) + have(gold, 1000) + have(stone, 1000)) / 3000.0
                             + 0.5 * r.wonder_prog;
    return 0.999 * (st + frac) / 4.0;
}

// --------------------------------------------------------------------- potential function
struct PotentialModel {
    std::array<std::vector<double>, 4> coef;
    std::array<double, 4> intercept = {};
    int n = 0;

    bool load(const std::string& path) {
        try {
            Json jarr = load_json_file(path);
            n = static_cast<int>(jarr.a.size());
            if (n == 0 || n > static_cast<int>(coef.size())) return false;
            for (int k = 0; k < n && k < 4; k++) {
                intercept[k] = jarr.a[k].num("intercept");
                const Json& jcoef = jarr.a[k]["coef"];
                if (jcoef.a.size() != static_cast<std::size_t>(feature_count)) return false;
                coef[k].resize(jcoef.a.size());
                for (size_t i = 0; i < jcoef.a.size(); i++) coef[k][i] = jcoef.a[i].n;
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    double eval(const std::vector<double>& phi) const {
        double sum = 0;
        for (int k = 0; k < n; k++) {
            double z = intercept[k];
            for (int i = 0; i < feature_count; i++) z += coef[k][i] * phi[i];
            sum += 1.0 / (1.0 + std::exp(-z));
        }
        return sum;
    }
};

// --------------------------------------------------------------------- ExtraTrees
struct ETNode {
    int   feature   = -1;
    float threshold = 0;
    float leaf_val  = 0;
    int   left      = -1;
    int   right     = -1;
};

struct ExtraTree {
    std::vector<ETNode> nodes;
    int n_features = 0;

    void build(const float* X, const float* y, const std::vector<int>& idxs,
               int nf, std::mt19937& rng, int min_leaf) {
        n_features = nf;
        nodes.clear();
        nodes.reserve(idxs.size() * 2);
        build_node(X, y, idxs, nf, rng, min_leaf);
    }

    int build_node(const float* X, const float* y, const std::vector<int>& idx,
                   int nf, std::mt19937& rng, int min_leaf) {
        int n = static_cast<int>(idx.size());
        int node_id = static_cast<int>(nodes.size());
        nodes.push_back({});

        double sum = 0, sum2 = 0;
        for (int i : idx) { sum += y[i]; sum2 += (double)y[i]*y[i]; }
        float mean = static_cast<float>(sum / n);

        if (n <= 2 * min_leaf) {
            nodes[node_id] = {-1, 0, mean, -1, -1};
            return node_id;
        }

        double total_var = sum2/n - (sum/n)*(sum/n);
        int   best_feat  = -1;
        float best_thresh = 0;
        double best_score = 0;

        for (int f = 0; f < nf; f++) {
            float mn = std::numeric_limits<float>::max();
            float mx = -std::numeric_limits<float>::max();
            for (int i : idx) {
                float v = X[(size_t)i * nf + f];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (mx - mn < 1e-9f) continue;

            std::uniform_real_distribution<float> dist(mn, mx);
            float thresh = dist(rng);

            int    nl = 0, nr = 0;
            double sl = 0, sl2 = 0, sr = 0, sr2 = 0;
            for (int i : idx) {
                float v  = X[(size_t)i * nf + f];
                float yi = y[i];
                if (v < thresh) { nl++; sl += yi; sl2 += (double)yi*yi; }
                else            { nr++; sr += yi; sr2 += (double)yi*yi; }
            }
            if (nl < min_leaf || nr < min_leaf) continue;

            double vl = nl > 0 ? sl2/nl - (sl/nl)*(sl/nl) : 0;
            double vr = nr > 0 ? sr2/nr - (sr/nr)*(sr/nr) : 0;
            double score = total_var - (double)nl/n * vl - (double)nr/n * vr;
            if (score > best_score) {
                best_score = score;
                best_feat  = f;
                best_thresh = thresh;
            }
        }

        if (best_feat < 0) {
            nodes[node_id] = {-1, 0, mean, -1, -1};
            return node_id;
        }

        std::vector<int> left_idx, right_idx;
        left_idx.reserve(n/2); right_idx.reserve(n/2);
        for (int i : idx) {
            if (X[(size_t)i * nf + best_feat] < best_thresh) left_idx.push_back(i);
            else                                               right_idx.push_back(i);
        }

        nodes[node_id].feature   = best_feat;
        nodes[node_id].threshold = best_thresh;
        int left_id  = build_node(X, y, left_idx,  nf, rng, min_leaf);
        int right_id = build_node(X, y, right_idx, nf, rng, min_leaf);
        nodes[node_id].left  = left_id;
        nodes[node_id].right = right_id;
        return node_id;
    }

    float predict_one(const float* x) const {
        int cur = 0;
        while (nodes[cur].feature >= 0)
            cur = x[nodes[cur].feature] < nodes[cur].threshold
                  ? nodes[cur].left : nodes[cur].right;
        return nodes[cur].leaf_val;
    }
};

struct ExtraTreesModel {
    std::vector<ExtraTree> trees;
    int n_features = 0;

    void fit(const std::vector<float>& X, const std::vector<float>& y,
             int n_samples, int nf, int n_trees, int min_leaf, int seed) {
        n_features = nf;
        trees.resize(n_trees);
        std::vector<int> all(n_samples);
        std::iota(all.begin(), all.end(), 0);
        for (int t = 0; t < n_trees; t++) {
            std::mt19937 rng(seed + t * 1337);
            trees[t].build(X.data(), y.data(), all, nf, rng, min_leaf);
        }
    }

    float predict_one(const float* x) const {
        double sum = 0;
        for (const auto& t : trees) sum += t.predict_one(x);
        return static_cast<float>(sum / trees.size());
    }
};

// --------------------------------------------------------------------- task loading
static std::vector<Task> load_tasks(const std::string& path, const std::string& key) {
    Json j = load_json_file(path);
    const Json& arr = j[key];
    std::vector<Task> out;
    for (const Json& t : arr.a)
        out.push_back({t.str("map"), t.str("civ"), t.inum("seed")});
    return out;
}

// --------------------------------------------------------------------- episode runner
static bool ep_done(const MacroEnv& env) {
    return env.done || env.sim.time + 1e-9 >= env.horizon;
}

static int age_to_int(const std::string& a) {
    if (a == "feudal")   return 1;
    if (a == "castle")   return 2;
    if (a == "imperial") return 3;
    return 0;
}

static JV evaluation_telemetry(const Simulation& sim, double horizon) {
    const auto& player = sim.players[1];
    const auto& stats = sim.gathering_stats[1];
    JV out;
    out["game_seconds"] = sim.time;
    out["timeout"] = player.wonder_done_at < 0 && sim.time + 1e-9 >= horizon;
    static constexpr const char* ages[] = {"feudal_seconds", "castle_seconds", "imperial_seconds"};
    for (int i = 0; i < 3; ++i) {
        const double time = player.age_completed_at[i];
        out[ages[i]] = time >= 0 ? JV(time) : JV(nullptr);
    }
    out["villagers_trained"] = stats.villagers_trained;
    out["water_scout_targets"] = stats.water_scout_targets;
    out["water_scout_routes"] = stats.water_scout_routes;
    out["scout_waypoints_checked"] = stats.scout_waypoints_checked;
    out["scout_waypoints_with_path"] = stats.scout_waypoints_with_path;
    out["transport_landings"] = stats.transport_landings;
    out["passengers_unloaded"] = stats.passengers_unloaded;
    const auto unload_orders = sim.commands.find("transport:unload");
    out["unload_orders"] = unload_orders == sim.commands.end() ? 0.0 : double(unload_orders->second[0]);
    out["unload_orders_accepted"] = unload_orders == sim.commands.end() ? 0.0 : double(unload_orders->second[1]);

    const auto count_food = [&out](const std::string& kind, const auto& amounts) {
        double total = 0;
        for (const auto& item : amounts) total += item.second;
        out[kind + "_harvested"] = static_cast<int>(amounts.size());
        out[kind + "_food_taken"] = total;
    };
    count_food("deer", stats.deer_taken);
    count_food("boar", stats.boar_taken);
    count_food("sheep", stats.sheep_taken);
    out["berry_food_taken"] = stats.berry_food_taken;
    out["farm_food_taken"] = stats.farm_food_taken;
    out["villager_shore_fish_food_taken"] = stats.villager_shore_fish_food_taken;
    out["fishing_ship_food_taken"] = stats.fishing_ship_food_taken;
    static constexpr const char* resources[] = {"food", "wood", "gold", "stone"};
    for (int i = 0; i < 4; ++i) {
        const std::string name = resources[i];
        out[name + "_villager_deposits"] = stats.deposits[i];
        out[name + "_loaded_return_tiles"] = stats.return_tiles[i];
        out[name + "_mean_tiles_per_deposit"] = stats.deposits[i] > 0
            ? JV(stats.delivered_return_tiles[i] / stats.deposits[i]) : JV(nullptr);
    }
    return out;
}

static EpResult extract_result(const MacroEnv& env, double wall) {
    EpResult r;
    const Player& p = env.sim.players[1];
    r.wonder    = p.wonder_done_at;
    r.age       = age_to_int(p.age);
    for (int i = 0; i < 3; i++) r.age_at[i] = p.age_completed_at[i];
    for (int i = 0; i < 4; i++) r.stock[i]   = p.stock[i];
    for (int i = 0; i < 4; i++) r.gathered[i] = p.gathered[i];
    r.techs           = static_cast<int>(p.techs.size());
    r.map_explored    = p.fog.explored_fraction();
    r.villager_deaths = p.villager_deaths;

    int first_tc_id = -1;
    for (int id : env.sim.world.buildings.order) {
        const Building* b = env.sim.world.buildings.get(id);
        if (!b || b->owner != 1) continue;
        if (b->kind == "town_center" && first_tc_id < 0) {
            first_tc_id = id;
            if (b->complete()) r.tc_done_at = 0;
        }
        if (b->kind == "wonder")
            r.wonder_prog = std::max(r.wonder_prog, b->progress);
        r.n_buildings++;
    }
    if (first_tc_id >= 0) {
        const std::string tc_b_actor = "building:" + std::to_string(first_tc_id);
        const std::string tc_q_actor = "town_center:" + std::to_string(first_tc_id);
        r.tc_placed_at = 0;
        for (const auto& ev : env.sim.events) {
            if (ev.kind == "construction_started" && ev.actor == tc_b_actor) {
                r.tc_placed_at = ev.time;
                if (r.tc_done_at == 0) r.tc_done_at = -1;
            } else if (ev.kind == "queue_started" && ev.actor == tc_q_actor && r.tc_done_at < 0) {
                r.tc_done_at = ev.time;
            }
        }
    }
    for (int id : env.sim.villagers.order) {
        const Villager* v = env.sim.villagers.get(id);
        if (v && v->owner == 1) r.villagers++;
    }

    // Villager mode time fractions (summed over all player-1 villagers, then normalized)
    double total_vt = 0;
    for (int id : env.sim.villagers.order) {
        const Villager* v = env.sim.villagers.get(id);
        if (!v || v->owner != 1) continue;
        r.vtime_gather      += v->time_gather_s;
        r.vtime_walk_res    += v->time_walk_resource_s;
        r.vtime_build       += v->time_build_s;
        r.vtime_walk_build  += v->time_walk_build_s;
        r.vtime_return      += v->time_return_s;
        r.vtime_idle        += v->idle_seconds;
        total_vt += v->time_gather_s + v->time_walk_resource_s + v->time_build_s
                  + v->time_walk_build_s + v->time_return_s + v->idle_seconds;
    }
    if (total_vt > 0) {
        r.vtime_gather     /= total_vt;
        r.vtime_walk_res   /= total_vt;
        r.vtime_build      /= total_vt;
        r.vtime_walk_build /= total_vt;
        r.vtime_return     /= total_vt;
        r.vtime_idle       /= total_vt;
    }

    if (env.sim.measure_gathering) r.telemetry = evaluation_telemetry(env.sim, env.horizon);
    r.wall_s     = wall;
    r.fitness_val = compute_fitness(r);
    return r;
}

struct DefinedScores {
    ActionScoreKind kind = ActionScoreKind::Undefined;
    std::vector<double> values;
    bool has_logits = false;
    std::vector<double> logits;
};

static void tree_action_scores(const ExtraTreesModel& trees, const std::vector<double>& phi,
                               const std::vector<int>& legal, std::vector<double>& scores) {
    scores.resize(legal.size());
    for (size_t j = 0; j < legal.size(); ++j) {
        std::vector<float> features(feature_count + A);
        for (int i = 0; i < feature_count; ++i) features[i] = static_cast<float>(phi[i]);
        for (int i = 0; i < A; ++i) features[feature_count + i] = (i == legal[j]) ? 1.0f : 0.0f;
        scores[j] = trees.predict_one(features.data());
    }
}

static int choose_action(PolicyType kind, const Params& params, const std::vector<double>& phi,
                          const std::vector<int>& legal, int prior, std::mt19937& rng, double eps,
                          DefinedScores* scored, bool* was_explored = nullptr) {
    // The epsilon draw stays first so a recorded score does not consume randomness.
    int explored = -1;
    if (eps > 0 &&
        std::uniform_real_distribution<>(0, 1)(rng) < eps)
        explored = legal[std::uniform_int_distribution<size_t>(0, legal.size()-1)(rng)];
    if (was_explored) *was_explored = explored >= 0;
    // Uniform tie-break draw, used only with --checklist-nudge off so the
    // default run consumes exactly the same random numbers as before.
    auto tie_draw = [&rng]() { return std::uniform_real_distribution<>(0, 1)(rng); };

    if (kind == PolicyType::Random || kind == PolicyType::Prior) {
        if (scored) *scored = {};
        if (explored >= 0) return explored;
        if (kind == PolicyType::Random)
            return legal[std::uniform_int_distribution<size_t>(0, legal.size()-1)(rng)];
        return prior;
    }

    if (kind == PolicyType::QTab) {
        std::vector<double> scores;
        tabular_q_values(params.Q.data(), agg_state(phi), A, legal, scores);
        if (scored) {
            scored->kind = ActionScoreKind::QValue;
            scored->values = scores;
        }
        if (explored >= 0) return explored;
        if (!checklist_nudge) return choose_scored_action_uniform_ties(legal, scores, 1e-12, tie_draw());
        return choose_scored_action(legal, scores, prior, 1e-12);
    }

    if (kind == PolicyType::QLin) {
        std::vector<double> scores;
        linear_q_values(params.W.data(), feature_count, phi.data(), legal, scores);
        if (scored) {
            scored->kind = ActionScoreKind::QValue;
            scored->values = scores;
        }
        if (explored >= 0) return explored;
        if (!checklist_nudge) return choose_scored_action_uniform_ties(legal, scores, 1e-12, tie_draw());
        return choose_scored_action(legal, scores, prior, 1e-12);
    }

    if (kind == PolicyType::QTrees) {
        if (scored && params.trees) {
            tree_action_scores(*params.trees, phi, legal, scored->values);
            scored->kind = ActionScoreKind::QValue;
        }
        if (explored >= 0) return explored;
        if (!checklist_nudge) {
            std::vector<double> scores;
            tree_action_scores(*params.trees, phi, legal, scores);
            return choose_scored_action_uniform_ties(legal, scores, 1e-9, tie_draw());
        }
        int best_j = 0; float best_q = -1e18f;
        int prior_j = -1;
        for (size_t j = 0; j < legal.size(); j++) {
            std::vector<float> x(feature_count + A);
            for (int i = 0; i < feature_count; i++) x[i] = static_cast<float>(phi[i]);
            for (int i = 0; i < A; i++) x[feature_count+i] = (i == legal[j]) ? 1.0f : 0.0f;
            float q = params.trees->predict_one(x.data());
            if (q > best_q) { best_q = q; best_j = static_cast<int>(j); }
            if (legal[j] == prior) {
                prior_j = static_cast<int>(j);
            }
        }
        if (prior_j >= 0) {
            std::vector<float> xp(feature_count + A);
            for (int i = 0; i < feature_count; i++) xp[i] = static_cast<float>(phi[i]);
            for (int i = 0; i < A; i++) xp[feature_count+i] = (i == prior) ? 1.0f : 0.0f;
            float qp = params.trees->predict_one(xp.data());
            if (qp >= best_q - 1e-9f) return prior;
        }
        return legal[best_j];
    }

    if (kind == PolicyType::Softmax) {
        if (scored) {
            softmax_logits_and_probabilities(params.W.data(), feature_count, phi.data(), legal, prior, params.beta,
                                             scored->logits, scored->values);
            scored->kind = ActionScoreKind::Probability;
            scored->has_logits = true;
        }
        if (explored >= 0) return explored;
        std::vector<double> z(legal.size());
        for (size_t j = 0; j < legal.size(); j++) {
            double dot = 0;
            for (int i = 0; i < feature_count; i++) dot += params.W[legal[j]*feature_count+i] * phi[i];
            z[j] = dot + (legal[j] == prior ? params.beta : 0.0);
        }
        if (params.greedy) {
            int best_j = 0;
            for (size_t j = 1; j < z.size(); j++) if (z[j] > z[best_j]) best_j = j;
            return legal[best_j];
        }
        double z_max = *std::max_element(z.begin(), z.end());
        double sum = 0;
        for (auto& zj : z) { zj = std::exp(zj - z_max); sum += zj; }
        for (auto& zj : z) zj /= sum;
        std::discrete_distribution<int> dist(z.begin(), z.end());
        return legal[dist(rng)];
    }
    if (explored >= 0) return explored;
    return prior;
}

static std::pair<std::vector<Step>, EpResult>
run_episode(const Task& task, PolicyType kind, const Params& params, double eps,
            uint64_t seed, bool record, const std::string& reward_mode,
            const std::string& checkpoint = {}, bool with_scores = false) {
    auto t0 = std::chrono::steady_clock::now();
    // Training episodes are train games; evaluation episodes take the phase that
    // evaluate() set (eval, or select for the selection pass).
    if (!ledger::start_game(checkpoint.empty() ? ledger::Train : ledger::current_phase(), H))
        throw std::runtime_error("game ledger: train game budget exhausted");
    // default_civ() is thread_local (model.hpp:344), so no mutex needed for parallel construction.
    // gen_map_size is set once in run_rl_train before any threads start.
    default_civ() = task.civ;
    std::string named = task.map == "gen" ? "" : task.map;
    auto env = std::make_unique<MacroEnv>(task.seed, H, 0.5, false, k_mech, named, 1);
    env->enable_wonder(H);
    // Only "cpp" keeps the age rewards on the last step; the other modes reproduce older runs.
    env->keep_age_rewards = reward_mode == "cpp";
    env->sim.measure_gathering = !checkpoint.empty();

    std::mt19937_64 rng64(seed);
    std::mt19937    rng(static_cast<uint32_t>(rng64()));

    std::vector<Step> traj;
    std::vector<int> act_counts(A, 0);
    std::vector<int> override_counts(A, 0);
    PriorOverrideCounts prior_counts;
    while (!ep_done(*env)) {
        auto phi   = observation(*env);
        const double time = env->sim.time;
        const int tick = env->sim.tick;
        const int player = env->pol.player;
        const int map_seed = env->sim.seed;
        auto legal = env->legal_indices();
        int  prior = env->prior_index();
        DefinedScores scored;
        bool explored = false;
        int  act   = choose_action(kind, params, phi, legal, prior, rng, eps,
                                   (record && with_scores) ? &scored : nullptr, &explored);
        if (act >= 0 && act < A) act_counts[act]++;
        const int overrides_before = prior_counts.overrides;
        prior_counts.add(legal, prior, act, explored);
        if (prior_counts.overrides != overrides_before && act >= 0 && act < A) override_counts[act]++;
        double r = env->step(act);
        if (record) {
            double step_r = (reward_mode == "fitness") ? 0.0 : r;
            Step step{std::move(phi), std::move(legal), prior, act, step_r, time};
            if (with_scores) {
                const std::vector<double>* values =
                    scored.kind == ActionScoreKind::Undefined ? nullptr : &scored.values;
                const std::vector<double>* logits =
                    scored.has_logits ? &scored.logits : nullptr;
                step.trace = make_action_trace(checkpoint, map_seed, tick, player, step.legal, act,
                                               scored.kind, values, eps, logits);
                step.has_trace = true;
            }
            traj.push_back(std::move(step));
        }
    }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EpResult res = extract_result(*env, wall);
    res.action_counts = act_counts;
    res.prior_counts = prior_counts;
    res.override_action_counts = override_counts;

    if (record && !traj.empty() && (reward_mode == "fitness" || reward_mode == "combined"))
        traj.back().reward += res.fitness_val;

    return {traj, res};
}

struct RoundResult {
    std::vector<Step> traj;
    EpResult res;
};

// Progress printed after each training batch: mean fitness with --legacy-fitness,
// otherwise the batch's Wonders finished.
static double batch_progress(const std::vector<RoundResult>& rounds, double mean_fit) {
    if (aoe::scoring::legacy_fitness()) return mean_fit;
    int wonders = 0;
    for (const auto& rr : rounds) wonders += rr.res.wonder >= 0;
    return wonders;
}
static const char* progress_label() { return aoe::scoring::legacy_fitness() ? " fit " : " wonders "; }

// Game outcomes of one batch of training episodes (episode i of the batch played
// train[(first + i) % train.size()]), so learning curves can be read as Wonder and
// age times instead of the fitness score.
static JV training_games(const std::vector<RoundResult>& rounds, const std::vector<Task>& train, int first) {
    JV out = JV::array();
    for (size_t i = 0; i < rounds.size(); ++i) {
        const Task& t = train[(first + i) % train.size()];
        const EpResult& r = rounds[i].res;
        JV g;
        g["map"] = t.map;
        g["seed"] = t.seed;
        g["civ"] = t.civ;
        g["wonder"] = r.wonder >= 0 ? JV(r.wonder) : JV(nullptr);
        g["wonder_prog"] = r.wonder_prog;
        g["age"] = r.age;
        g["feudal_at"] = r.age_at[0] >= 0 ? JV(r.age_at[0]) : JV(nullptr);
        g["castle_at"] = r.age_at[1] >= 0 ? JV(r.age_at[1]) : JV(nullptr);
        g["imperial_at"] = r.age_at[2] >= 0 ? JV(r.age_at[2]) : JV(nullptr);
        int noop = r.action_counts.empty() ? 0 : r.action_counts[0];
        int total = 0;
        for (int c : r.action_counts) total += c;
        int top = 0;
        for (size_t a = 1; a < r.action_counts.size(); ++a)
            if (r.action_counts[a] > r.action_counts[top]) top = static_cast<int>(a);
        g["decisions"] = total;
        g["noop_decisions"] = noop;
        g["top_action"] = top;
        g["top_action_decisions"] = r.action_counts.empty() ? 0 : r.action_counts[top];
        out.push_back(g);
    }
    return out;
}

static std::vector<RoundResult>
run_round(const std::vector<Task>& train, int done, int nb, PolicyType kind,
          const Params& params, double eps, bool record, const std::string& reward_mode,
          int seed_base, const std::string& checkpoint = {}, bool with_scores = false) {
    std::vector<RoundResult> results(nb);
    run_checked_workers(nb, [&](int i) {
        const Task& task = train[(done + i) % train.size()];
        uint64_t seed = static_cast<uint64_t>(seed_base + done + i);
        try {
            auto [traj, res] = run_episode(task, kind, params, eps, seed, record, reward_mode,
                                           checkpoint, with_scores);
            results[i].traj = std::move(traj);
            results[i].res  = res;
            if (checkpoint.empty()) {
                std::lock_guard<std::mutex> lock(training_prior_mutex);
                training_prior_counts.merge(res.prior_counts);
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("match failed: phase=") +
                (checkpoint.empty() ? "training" : "evaluation") + " map=" + task.map +
                " map_seed=" + std::to_string(task.seed) + " civ=" + task.civ +
                " policy_seed=" + std::to_string(seed) + " checkpoint=" + checkpoint +
                ": " + e.what());
        } catch (...) {
            throw std::runtime_error(std::string("match failed with non-standard exception: phase=") +
                (checkpoint.empty() ? "training" : "evaluation") + " map=" + task.map +
                " map_seed=" + std::to_string(task.seed) + " civ=" + task.civ +
                " policy_seed=" + std::to_string(seed) + " checkpoint=" + checkpoint);
        }
    });
    return results;
}

static JV serialize_checkpoint(PolicyType kind, const Params& p) {
    JV ck;
    if (kind == PolicyType::QTab) {
        ck["kind"] = "q_tab";
        ck["agg_state_version"] = "v1_672";
        ck["n_states"] = S;
        ck["n_actions"] = A;
        JV q = JV::array();
        for (double v : p.Q) q.push_back(JV(v));
        ck["Q"] = std::move(q);
    } else if (kind == PolicyType::QLin) {
        ck["kind"] = "q_lin";
        ck["observation_version"] = observation_version;
        ck["n_actions"] = A;
        ck["n_features"] = feature_count;
        int nonfinite = 0;
        JV w = JV::array();
        for (double v : p.W) {
            if (!std::isfinite(v)) ++nonfinite;
            w.push_back(JV(v));
        }
        ck["nonfinite_weights"] = nonfinite;
        ck["W"] = std::move(w);
    } else if (kind == PolicyType::Softmax) {
        ck["kind"] = "softmax";
        ck["observation_version"] = observation_version;
        ck["critic_version"] = observation_version;
        ck["n_actions"] = A;
        ck["n_features"] = feature_count;
        ck["beta"] = p.beta;
        JV w = JV::array();
        for (double v : p.W) w.push_back(JV(v));
        ck["W"] = std::move(w);
        if (!p.w.empty()) {
            JV cw = JV::array();
            for (double v : p.w) cw.push_back(JV(v));
            ck["critic_w"] = std::move(cw);
        }
    } else if (kind == PolicyType::QTrees && p.trees) {
        ck["kind"] = "extra_trees";
        ck["observation_version"] = observation_version;
        ck["n_features"] = p.trees->n_features;
        ck["n_trees"] = static_cast<int>(p.trees->trees.size());
        JV trees = JV::array();
        for (const auto& t : p.trees->trees) {
            JV nodes = JV::array();
            for (const auto& nd : t.nodes) {
                JV row = JV::array();
                row.push_back(JV(nd.feature));
                row.push_back(JV(static_cast<double>(nd.threshold)));
                row.push_back(JV(static_cast<double>(nd.leaf_val)));
                row.push_back(JV(nd.left));
                row.push_back(JV(nd.right));
                nodes.push_back(std::move(row));
            }
            trees.push_back(std::move(nodes));
        }
        ck["trees"] = std::move(trees);
    } else if (kind == PolicyType::Prior) {
        ck["kind"] = "prior_checklist";
    } else {
        ck["kind"] = "random_legal";
    }
    return ck;
}

static JV rate_or_null(double rate) { return std::isfinite(rate) ? JV(rate) : JV(nullptr); }

// Decision counts and override rate against the checklist, for one game or a sum.
static JV prior_override_json(const PriorOverrideCounts& c) {
    JV j;
    j["decisions"] = c.decisions;
    j["checklist_illegal"] = c.prior_illegal;
    j["checklist_forced"] = c.forced;
    j["choice_decisions"] = c.choice;
    j["overrides"] = c.overrides;
    j["override_rate"] = rate_or_null(c.override_rate());
    j["explored_decisions"] = c.explored;
    j["explored_overrides"] = c.explored_overrides;
    j["policy_override_rate"] = rate_or_null(c.policy_override_rate());
    return j;
}

// Equal-game-budget support (set by run_rl_train).
//   g_select_tasks   when not empty, the final policy is also played greedily on these
//                    tasks (phase "select") and the result is kept in g_selection
//   g_final_episodes the episode count of the final checkpoint
//   g_final_eval_only skip the halfway checkpoint evaluations on the test tasks
static std::vector<Task> g_select_tasks;
static int g_final_episodes = -1;
static bool g_final_eval_only = false;
static JV g_selection;
static bool g_has_selection = false;

static bool want_checkpoint_eval(int done) {
    return !g_final_eval_only || done == g_final_episodes;
}

static JV evaluate_on(const std::vector<Task>& test, PolicyType kind, const Params& eval_params,
                      int workers, const std::string& checkpoint, int episode_num);

static JV evaluate(const std::vector<Task>& test, PolicyType kind, const Params& eval_params,
                   int workers, const std::string& checkpoint, int episode_num = 0) {
    JV ev;
    {
        ledger::PhaseScope phase(ledger::Eval);
        ev = evaluate_on(test, kind, eval_params, workers, checkpoint, episode_num);
    }
    if (!g_select_tasks.empty() && episode_num == g_final_episodes && !g_has_selection) {
        ledger::PhaseScope phase(ledger::Select);
        g_selection = evaluate_on(g_select_tasks, kind, eval_params, workers, checkpoint + "/select", episode_num);
        g_selection["episodes"] = episode_num;
        g_has_selection = true;
    }
    return ev;
}

static JV evaluate_on(const std::vector<Task>& test, PolicyType kind, const Params& eval_params,
                      int workers, const std::string& checkpoint, int episode_num) {
    Params ep = eval_params;
    ep.greedy = true;
    int n = static_cast<int>(test.size());
    std::vector<RoundResult> all_res;
    for (int done = 0; done < n; ) {
        int nb = std::min(workers, n - done);
        auto batch = run_round(test, done, nb, kind, ep, 0.0, trace_inputs, "cpp", 1000,
                               checkpoint, trace_inputs);
        for (auto& r : batch) all_res.push_back(std::move(r));
        done += nb;
    }

    double sum_fit = 0;
    int n_wonder = 0, n_castle = 0, n_imperial = 0;
    double sum_wt = 0;
    int n_wt = 0;
    JV games = JV::array();
    PriorOverrideCounts eval_prior_counts;
    std::vector<double> game_override_rates;

    for (int i = 0; i < n; i++) {
        const auto& r = all_res[i].res;
        sum_fit += r.fitness_val;
        if (r.wonder >= 0) { n_wonder++; sum_wt += r.wonder; n_wt++; }
        if (r.age >= 2) n_castle++;
        if (r.age >= 3) n_imperial++;
        JV g;
        g["telemetry"]       = r.telemetry;
        g["evaluation_wall_seconds"] = r.wall_s;
        g["map"]             = test[i].map;
        g["seed"]            = test[i].seed;
        g["civ"]             = test[i].civ;
        if (aoe::scoring::legacy_fitness()) g["fitness"] = r.fitness_val;
        g["wonder"]          = (r.wonder >= 0) ? JV(r.wonder) : JV(nullptr);
        g["wonder_prog"]     = r.wonder_prog;
        g["age"]             = r.age;
        g["tc_placed_at"]    = (r.tc_placed_at >= 0) ? JV(r.tc_placed_at) : JV(nullptr);
        g["tc_done_at"]      = (r.tc_done_at >= 0) ? JV(r.tc_done_at) : JV(nullptr);
        g["feudal_at"]       = (r.age_at[0] >= 0) ? JV(r.age_at[0]) : JV(nullptr);
        g["castle_at"]       = (r.age_at[1] >= 0) ? JV(r.age_at[1]) : JV(nullptr);
        g["imperial_at"]     = (r.age_at[2] >= 0) ? JV(r.age_at[2]) : JV(nullptr);
        g["villagers"]       = r.villagers;
        g["gathered_food"]    = r.gathered[0];
        g["gathered_wood"]    = r.gathered[1];
        g["gathered_gold"]    = r.gathered[2];
        g["gathered_stone"]   = r.gathered[3];
        g["stock_food"]       = r.stock[0];
        g["stock_wood"]       = r.stock[1];
        g["stock_gold"]       = r.stock[2];
        g["stock_stone"]      = r.stock[3];
        g["techs"]            = r.techs;
        g["map_explored"]     = r.map_explored;
        g["villager_deaths"]  = r.villager_deaths;
        g["n_buildings"]      = r.n_buildings;
        g["vtime_gather"]     = r.vtime_gather;
        g["vtime_walk_res"]   = r.vtime_walk_res;
        g["vtime_build"]      = r.vtime_build;
        g["vtime_walk_build"] = r.vtime_walk_build;
        g["vtime_return"]     = r.vtime_return;
        g["vtime_idle"]       = r.vtime_idle;
        JV acounts = JV::array();
        for (int c : r.action_counts) acounts.push_back(JV(c));
        g["action_counts"]    = acounts;
        // Greedy evaluation (epsilon 0): every override is the policy's own choice.
        g["checklist"] = prior_override_json(r.prior_counts);
        g["prior_override_rate"] = rate_or_null(r.prior_counts.override_rate());
        JV ocounts = JV::array();
        for (int c : r.override_action_counts) ocounts.push_back(JV(c));
        g["override_action_counts"] = ocounts;
        eval_prior_counts.merge(r.prior_counts);
        if (std::isfinite(r.prior_counts.override_rate())) game_override_rates.push_back(r.prior_counts.override_rate());
        if (trace_inputs) {
            JV decisions = JV::array();
            JV final_outcome;
            final_outcome["wonder"] = (r.wonder >= 0) ? JV(r.wonder) : JV(nullptr);
            if (aoe::scoring::legacy_fitness()) final_outcome["fitness"] = r.fitness_val;
            final_outcome["age"] = r.age;
            for (const auto& step : all_res[i].traj) {
                JV row;
                row["time"] = step.time;
                row["action"] = step.action;
                row["prior"] = step.prior_action;
                row["map"] = test[i].map;
                row["civ"] = test[i].civ;
                row["episode"] = episode_num;
                row["temperature"] = 0.0;
                row["inputs"] = JV::array();
                for (double value : step.phi) row["inputs"].push_back(JV(value));
                row["legal"] = JV::array();
                for (int action : step.legal) row["legal"].push_back(JV(action));
                if (step.has_trace) {
                    row["checkpoint"] = step.trace.checkpoint;
                    row["map_seed"] = step.trace.map_seed;
                    row["game_tick"] = step.trace.game_tick;
                    row["player"] = step.trace.player;
                    row["epsilon"] = step.trace.epsilon;
                    if (step.trace.kind == ActionScoreKind::Undefined) {
                        row["score_kind"] = JV(nullptr);
                        row["scores"] = JV(nullptr);
                        row["logits"] = JV(nullptr);
                    } else {
                        row["score_kind"] = action_score_kind_name(step.trace.kind);
                        row["scores"] = JV::array();
                        for (const auto& item : step.trace.legal)
                            row["scores"].push_back(JV(item.value));
                        if (step.trace.has_logits) {
                            row["logits"] = JV::array();
                            for (double lg : step.trace.logits) row["logits"].push_back(JV(lg));
                        } else {
                            row["logits"] = JV(nullptr);
                        }
                    }
                }
                row["outcome"] = final_outcome;
                decisions.push_back(row);
            }
            g["decisions"] = std::move(decisions);
        }
        games.push_back(g);
    }

    JV ev;
    if (aoe::scoring::legacy_fitness()) ev["fitness"] = sum_fit / n;
    ev["wonder_rate"]   = static_cast<double>(n_wonder) / n;
    ev["wonder_time"]   = n_wt > 0 ? JV(sum_wt / n_wt) : JV(nullptr);
    ev["castle_rate"]   = static_cast<double>(n_castle) / n;
    ev["imperial_rate"] = static_cast<double>(n_imperial) / n;
    ev["checklist"]     = prior_override_json(eval_prior_counts);
    ev["prior_override_rate"] = rate_or_null(eval_prior_counts.override_rate());  // pooled over all games
    double mean_rate = 0;
    for (double rate : game_override_rates) mean_rate += rate;
    ev["prior_override_rate_game_mean"] =
        game_override_rates.empty() ? JV(nullptr) : JV(mean_rate / game_override_rates.size());
    ev["games_with_override"] = static_cast<int>(
        std::count_if(game_override_rates.begin(), game_override_rates.end(), [](double rate) { return rate > 0; }));
    ev["checkpoint"]    = checkpoint;
    ev["checkpoint_params"] = serialize_checkpoint(kind, eval_params);
    ev["games"]         = games;
    return ev;
}


// Imitate the scripted policy, optionally querying it on learner-visited states.
static JV run_imitation(const std::string& algo, const std::vector<Task>& train,
                        const std::vector<Task>& test, int episodes, int workers,
                        double learning_rate) {
    const double lr = learning_rate > 0 ? learning_rate : 0.03;
    std::vector<double> weights(A * feature_count, 0.0);
    std::vector<Step> dataset;
    JV curve = JV::array();
    int done = 0;
    auto start = std::chrono::steady_clock::now();
    while (done < episodes) {
        const int count = std::min(workers, episodes - done);
        Params behavior;
        behavior.W = weights;
        behavior.beta = 0.0;
        // Seed the learner with one batch of expert play. Subsequent DAgger
        // batches are generated by the learner and labeled by the expert.
        const bool learner_states = algo == "dagger" && done > 0;
        auto demonstrations = run_round(train, done, count,
                                        learner_states ? PolicyType::Softmax : PolicyType::Prior,
                                        behavior, 0.0, true, "cpp", 7);  // rewards are not used here
        for (const auto& match : demonstrations) {
            for (auto step : match.traj) {
                if (learner_states) step.action = step.prior_action;
                dataset.push_back(std::move(step));
            }
        }
        std::vector<double> gradient(weights.size(), 0.0);
        std::vector<int> expert_action_counts(A, 0);
        int samples = 0, correct = 0;
        double loss = 0;
        {
            for (const auto& step : dataset) {
                const int expert_action = step.action;
                const auto it = std::find(step.legal.begin(), step.legal.end(), expert_action);
                if (it == step.legal.end() || expert_action < 0 || expert_action >= A)
                    throw std::runtime_error("expert action is not legal");
                ++expert_action_counts[expert_action];
                const size_t label = static_cast<size_t>(it - step.legal.begin());
                std::vector<double> logits, probabilities;
                softmax_logits_and_probabilities(weights.data(), feature_count, step.phi.data(),
                                                  step.legal, step.prior_action, 0.0, logits, probabilities);
                loss -= std::log(std::max(probabilities[label], 1e-300));
                correct += std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())) ==
                           static_cast<std::ptrdiff_t>(label);
                for (size_t j = 0; j < step.legal.size(); ++j) {
                    const double error = (j == label ? 1.0 : 0.0) - probabilities[j];
                    for (int i = 0; i < feature_count; ++i)
                        gradient[step.legal[j] * feature_count + i] += error * step.phi[i];
                }
                ++samples;
            }
        }
        if (!samples) throw std::runtime_error("no expert decisions collected");
        for (size_t i = 0; i < weights.size(); ++i) weights[i] += lr * gradient[i] / samples;
        done += count;
        JV point;
        point["episodes"] = done;
        point["states_from"] = learner_states ? "learner" : "expert";
        point["decisions"] = samples;
        point["cross_entropy"] = loss / samples;
        point["action_agreement"] = static_cast<double>(correct) / samples;
        point["expert_action_counts"] = JV::array();
        for (int count : expert_action_counts) point["expert_action_counts"].push_back(JV(count));
        curve.push_back(point);
    }

    Params learned;
    learned.W = weights;
    learned.beta = 0.0;
    learned.greedy = true;
    const double train_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    JV evaluation = evaluate(test, PolicyType::Softmax, learned, workers,
                             algo + "@" + std::to_string(done), done);
    evaluation["episodes"] = done;
    evaluation["train_wall_s"] = train_wall;
    JV evals = JV::array();
    evals.push_back(evaluation);
    JV result;
    result["algo"] = algo;
    result["expert"] = "scripted_prior";
    result["episodes"] = done;
    result["wall_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result["train_curve"] = curve;
    result["evals"] = evals;
    return result;
}

// --------------------------------------------------------------------- Q-table
static JV run_q_tab(const std::vector<Task>& train, const std::vector<Task>& test,
                    int episodes, int workers, double lr, double eps,
                    const std::string& reward_mode) {
    std::vector<double> Q(S * A, 0.0);
    double alpha = lr > 0 ? lr : 0.2;
    int done = 0;
    auto t0 = std::chrono::steady_clock::now();
    JV log = JV::array(), curve = JV::array();
    std::set<int> ckpts = {episodes/2, episodes};

    while (done < episodes) {
        int nb = std::min(workers, episodes - done);
        Params p; p.Q = Q;
        auto rounds = run_round(train, done, nb, PolicyType::QTab, p, eps, true, reward_mode, 7);

        for (auto& rr : rounds) {
            const auto& traj = rr.traj;
            for (size_t t = 0; t < traj.size(); t++) {
                int s  = agg_state(traj[t].phi);
                int a  = traj[t].action;
                double r = traj[t].reward;
                double target = r;
                if (t + 1 < traj.size()) {
                    int s2 = agg_state(traj[t+1].phi);
                    double best = -1e18;
                    for (int b : traj[t+1].legal) best = std::max(best, Q[s2*A+b]);
                    target = r + best;
                }
                Q[s*A+a] += alpha * (target - Q[s*A+a]);
            }
        }

        double mean_ret = 0, mean_fit = 0;
        for (auto& rr : rounds) {
            double ret = 0; for (auto& st : rr.traj) ret += st.reward;
            mean_ret += ret; mean_fit += rr.res.fitness_val;
        }
        mean_ret /= nb; mean_fit /= nb;
        done += nb;
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; if (aoe::scoring::legacy_fitness()) cp["mean_fitness"] = mean_fit;
        cp["games"] = training_games(rounds, train, done - nb);
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "q_tab ep " << done << " ret " << mean_ret << progress_label() << batch_progress(rounds, mean_fit)
                  << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done) && want_checkpoint_eval(done)) {
            Params ep; ep.Q = Q;
            JV ev = evaluate(test, PolicyType::QTab, ep, workers, "q_tab@" + std::to_string(done), done);
            ev["episodes"]     = done;
            ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: wonders " << ev["wonder_rate"].d_ << "\n" << std::flush;
        }
    }

    int visited = 0;
    for (int s = 0; s < S; s++)
        for (int a = 0; a < A; a++) if (std::abs(Q[s*A+a]) > 0) { visited++; break; }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "q_tab"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve; out["states_visited"] = visited;
    return out;
}


// Dyna-Q using the most recently observed successor for each discrete state-action pair.
static JV run_dyna_q(const std::vector<Task>& train, const std::vector<Task>& test,
                     int episodes, int workers, double learning_rate, double epsilon,
                     double gamma, int planning_steps, int planning_seed, const std::string& reward_mode) {
    struct Transition {
        int next = 0;
        std::vector<int> legal;
        double reward = 0;
        bool terminal = false, observed = false;
    };
    std::vector<double> q(S * A, 0.0);
    std::vector<Transition> model(S * A);
    std::vector<int> keys;
    std::mt19937 rng(static_cast<unsigned>(planning_seed));
    const double alpha = learning_rate > 0 ? learning_rate : 0.2;
    int done = 0, planning_updates = 0;
    JV curve = JV::array();
    auto start = std::chrono::steady_clock::now();
    auto update = [&](int key, const Transition& transition) {
        double next = 0;
        bool found = false;
        if (!transition.terminal) {
            for (int action : transition.legal) {
                double value = q[transition.next * A + action];
                if (!found || value > next) { next = value; found = true; }
            }
        }
        const double target = transition.reward + gamma * next;
        q[key] += alpha * (target - q[key]);
    };
    while (done < episodes) {
        int batch = std::min(workers, episodes - done);
        Params behavior;
        behavior.Q = q;
        auto rounds = run_round(train, done, batch, PolicyType::QTab, behavior,
                                epsilon, true, reward_mode, 7);
        double mean_return = 0, mean_fitness = 0;
        for (const auto& match : rounds) {
            mean_fitness += match.res.fitness_val;
            for (size_t t = 0; t < match.traj.size(); ++t) {
                const auto& step = match.traj[t];
                const int state = agg_state(step.phi);
                const int key = state * A + step.action;
                const bool terminal = t + 1 == match.traj.size();
                Transition transition;
                transition.reward = step.reward;
                transition.terminal = terminal;
                transition.observed = true;
                if (!terminal) {
                    transition.next = agg_state(match.traj[t + 1].phi);
                    transition.legal = match.traj[t + 1].legal;
                }
                if (!model[key].observed) keys.push_back(key);
                model[key] = transition;
                update(key, transition);
                for (int i = 0; i < planning_steps; ++i) {
                    std::uniform_int_distribution<size_t> sample(0, keys.size() - 1);
                    const int simulated = keys[sample(rng)];
                    update(simulated, model[simulated]);
                    ++planning_updates;
                }
                mean_return += step.reward;
            }
        }
        done += batch;
        JV point;
        point["episodes"] = done;
        point["mean_return"] = mean_return / batch;
        if (aoe::scoring::legacy_fitness()) point["mean_fitness"] = mean_fitness / batch;
        point["model_pairs"] = static_cast<int>(keys.size());
        point["games"] = training_games(rounds, train, done - batch);
        point["planning_updates"] = planning_updates;
        curve.push_back(point);
    }
    const double train_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Params frozen;
    frozen.Q = q;
    JV evaluation = evaluate(test, PolicyType::QTab, frozen, workers,
                             "dyna_q@" + std::to_string(done), done);
    evaluation["episodes"] = done;
    evaluation["train_wall_s"] = train_wall;
    JV evals = JV::array();
    evals.push_back(evaluation);
    JV result;
    result["algo"] = "dyna_q";
    result["episodes"] = done;
    result["wall_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result["train_curve"] = curve;
    result["evals"] = evals;
    result["planning_steps"] = planning_steps;
    result["planning_seed"] = planning_seed;
    result["gamma"] = gamma;
    return result;
}

// --------------------------------------------------------------------- linear Q-family
static JV run_lin(const std::string& algo, const std::vector<Task>& train,
                  const std::vector<Task>& test, int episodes, int workers,
                  double lr, double eps, const std::string& reward_mode,
                  double sarsa_gamma, double sarsa_lambda) {
    std::vector<double> W(A * feature_count, 0.0);
    double alpha = lr > 0 ? lr : 0.02;
    const bool sarsa = algo == "sarsa_lin";
    int done = 0;
    auto t0 = std::chrono::steady_clock::now();
    JV log = JV::array(), curve = JV::array();
    std::set<int> ckpts = {episodes/2, episodes};

    while (done < episodes) {
        int nb = std::min(workers, episodes - done);
        Params p; p.W = W;
        auto rounds = run_round(train, done, nb, PolicyType::QLin, p, eps, true, reward_mode, 7);

        for (auto& rr : rounds) {
            const auto& traj = rr.traj;
            if (algo == "mc_lin") {
                double G = 0;
                for (int t = static_cast<int>(traj.size()) - 1; t >= 0; t--) {
                    G += traj[t].reward;
                    int a = traj[t].action;
                    const auto& phi = traj[t].phi;
                    double q = 0; for (int i = 0; i < feature_count; i++) q += W[a*feature_count+i] * phi[i];
                    double delta = G - q;
                    for (int i = 0; i < feature_count; i++) W[a*feature_count+i] += alpha * delta * phi[i];
                }
            } else {
                std::vector<double> z(A * feature_count, 0.0);
                for (size_t t = 0; t < traj.size(); t++) {
                    int a = traj[t].action;
                    const auto& phi = traj[t].phi;
                    double q = 0; for (int i = 0; i < feature_count; i++) q += W[a*feature_count+i] * phi[i];
                    double nxt = 0;
                    if (t + 1 < traj.size()) {
                        const auto& phi2  = traj[t+1].phi;
                        const auto& leg2  = traj[t+1].legal;
                        int a2 = traj[t+1].action;
                        if (sarsa) {
                            for (int i = 0; i < feature_count; i++) nxt += W[a2*feature_count+i] * phi2[i];
                        } else {
                            nxt = max_linear_q(W, phi2, leg2);
                        }
                    }
                    const double delta = traj[t].reward + (sarsa ? sarsa_gamma * nxt : nxt) - q;
                    if (sarsa) {
                        accumulate_sarsa_trace(z, a, phi, sarsa_gamma * sarsa_lambda);
                        for (int ai = 0; ai < A*feature_count; ai++) W[ai] += alpha * delta * z[ai];
                    } else {
                        for (int i = 0; i < feature_count; i++) W[a*feature_count+i] += alpha * delta * phi[i];
                    }
                }
            }
        }

        double mean_ret = 0, mean_fit = 0;
        for (auto& rr : rounds) {
            double ret = 0; for (auto& st : rr.traj) ret += st.reward;
            mean_ret += ret; mean_fit += rr.res.fitness_val;
        }
        mean_ret /= nb; mean_fit /= nb;
        done += nb;
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; if (aoe::scoring::legacy_fitness()) cp["mean_fitness"] = mean_fit;
        cp["games"] = training_games(rounds, train, done - nb);
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << algo << " ep " << done << " ret " << mean_ret << progress_label() << batch_progress(rounds, mean_fit)
                  << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done) && want_checkpoint_eval(done)) {
            Params ep; ep.W = W;
            JV ev = evaluate(test, PolicyType::QLin, ep, workers, algo + "@" + std::to_string(done), done);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: wonders " << ev["wonder_rate"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = algo; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve;
    return out;
}


// Multi-match linear Q-learning with proportional prioritized replay.
static JV run_prioritized_replay(const std::vector<Task>& train, const std::vector<Task>& test,
                                 int episodes, int workers, double learning_rate, double epsilon,
                                 double gamma, const std::string& reward_mode, int replay_seed,
                                 int replay_capacity, int replay_warmup, int updates_per_step,
                                 double priority_alpha, double importance_beta) {
    struct Experience {
        std::vector<double> phi, next_phi;
        std::vector<int> next_legal;
        int action;
        double reward, priority;
        bool terminal;
    };
    const size_t capacity = static_cast<size_t>(replay_capacity);
    const size_t warmup = static_cast<size_t>(replay_warmup);
    constexpr double priority_floor = 1e-6;
    const double rate = learning_rate > 0 ? learning_rate : 0.02;
    std::vector<double> weights(A * feature_count, 0.0);
    std::vector<Experience> replay;
    size_t replace_at = 0;
    std::mt19937 rng(static_cast<unsigned>(replay_seed));
    int done = 0, updates = 0;
    JV curve = JV::array();
    auto start = std::chrono::steady_clock::now();

    auto td_error = [&](const Experience& sample) {
        double q = 0;
        for (int i = 0; i < feature_count; ++i)
            q += weights[sample.action * feature_count + i] * sample.phi[i];
        double next = 0;
        bool found = false;
        if (!sample.terminal) {
            for (int action : sample.next_legal) {
                double value = 0;
                for (int i = 0; i < feature_count; ++i)
                    value += weights[action * feature_count + i] * sample.next_phi[i];
                if (!found || value > next) { next = value; found = true; }
            }
        }
        return sample.reward + gamma * next - q;
    };

    while (done < episodes) {
        const int batch = std::min(workers, episodes - done);
        Params behavior;
        behavior.W = weights;
        const auto trajectories = run_round(train, done, batch, PolicyType::QLin,
                                            behavior, epsilon, true, reward_mode, 7);
        double mean_return = 0, mean_fitness = 0;
        for (const auto& match : trajectories) {
            mean_fitness += match.res.fitness_val;
            for (size_t t = 0; t < match.traj.size(); ++t) {
                const auto& step = match.traj[t];
                mean_return += step.reward;
                bool terminal = t + 1 == match.traj.size();
                Experience sample{step.phi, terminal ? std::vector<double>{} : match.traj[t + 1].phi,
                                  terminal ? std::vector<int>{} : match.traj[t + 1].legal,
                                  step.action, step.reward, 0.0, terminal};
                sample.priority = std::fabs(td_error(sample)) + priority_floor;
                if (replay.size() < capacity) replay.push_back(std::move(sample));
                else {
                    replay[replace_at] = std::move(sample);
                    replace_at = (replace_at + 1) % capacity;
                }
                if (replay.size() < warmup) continue;
                for (int update = 0; update < updates_per_step; ++update) {
                    std::vector<double> probabilities;
                    probabilities.reserve(replay.size());
                    for (const auto& item : replay)
                        probabilities.push_back(std::pow(item.priority, priority_alpha));
                    std::discrete_distribution<size_t> choose(probabilities.begin(), probabilities.end());
                    const size_t chosen = choose(rng);
                    const double min_weight = *std::min_element(probabilities.begin(), probabilities.end());
                    const double correction = std::pow(min_weight / probabilities[chosen], importance_beta);
                    Experience& item = replay[chosen];
                    const double delta = td_error(item);
                    for (int i = 0; i < feature_count; ++i)
                        weights[item.action * feature_count + i] += rate * correction * delta * item.phi[i];
                    item.priority = std::fabs(td_error(item)) + priority_floor;
                    ++updates;
                }
            }
        }
        done += batch;
        JV point;
        point["episodes"] = done;
        point["mean_return"] = mean_return / batch;
        if (aoe::scoring::legacy_fitness()) point["mean_fitness"] = mean_fitness / batch;
        point["replay_size"] = static_cast<int>(replay.size());
        point["games"] = training_games(trajectories, train, done - batch);
        point["replay_updates"] = updates;
        curve.push_back(point);
    }
    const double train_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Params frozen;
    frozen.W = weights;
    JV evaluation = evaluate(test, PolicyType::QLin, frozen, workers,
                             "prioritized_replay_lin@" + std::to_string(done), done);
    evaluation["episodes"] = done;
    evaluation["train_wall_s"] = train_wall;
    JV evals = JV::array();
    evals.push_back(evaluation);
    JV out;
    out["algo"] = "prioritized_replay_lin";
    out["episodes"] = done;
    out["wall_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out["train_curve"] = curve;
    out["evals"] = evals;
    out["gamma"] = gamma;
    out["priority_alpha"] = priority_alpha;
    out["importance_beta"] = importance_beta;
    out["priority_floor"] = priority_floor;
    out["replay_capacity"] = static_cast<int>(capacity);
    out["replay_warmup"] = static_cast<int>(warmup);
    out["updates_per_step"] = updates_per_step;
    out["replay_seed"] = replay_seed;
    return out;
}

// --------------------------------------------------------------------- batch collection
static std::pair<std::vector<std::vector<Step>>, std::vector<EpResult>>
collect_batch(const std::vector<Task>& train, int n_episodes, int workers, double epsilon,
              const std::string& reward_mode) {
    Params p;
    std::vector<std::vector<Step>> trajs;
    std::vector<EpResult>          results;
    int done = 0;
    while (done < n_episodes) {
        int nb = std::min(workers, n_episodes - done);
        auto rounds = run_round(train, done, nb, PolicyType::Prior, p, epsilon, true, reward_mode, 500);
        for (auto& rr : rounds) {
            trajs.push_back(std::move(rr.traj));
            results.push_back(rr.res);
        }
        done += nb;
        std::cout << "batch ep " << done << "\n" << std::flush;
    }
    return {trajs, results};
}

static int batch_prior_overrides(const std::vector<std::vector<Step>>& trajectories) {
    int overrides = 0;
    for (const auto& trajectory : trajectories)
        overrides += std::count_if(trajectory.begin(), trajectory.end(), [](const Step& step) {
            return step.action != step.prior_action;
        });
    return overrides;
}

// --------------------------------------------------------------------- FQI
static JV run_fqi_trees(const std::vector<Task>& train, const std::vector<Task>& test,
                         int episodes, int workers, double epsilon, const std::string& reward_mode) {
    auto t0 = std::chrono::steady_clock::now();
    auto [trajs, results] = collect_batch(train, episodes, workers, epsilon, reward_mode);

    struct Trans {
        std::vector<float> x;
        float r;
        std::vector<float> phi_next;
        std::vector<int>   legal_next;
        bool terminal;
    };
    std::vector<Trans> trans;
    for (const auto& traj : trajs) {
        for (size_t t = 0; t < traj.size(); t++) {
            Trans tr;
            tr.x.resize(feature_count + A);
            for (int i = 0; i < feature_count; i++) tr.x[i] = static_cast<float>(traj[t].phi[i]);
            for (int i = 0; i < A; i++) tr.x[feature_count+i] = (i == traj[t].action) ? 1.0f : 0.0f;
            tr.r = static_cast<float>(traj[t].reward);
            if (t + 1 < traj.size()) {
                tr.terminal = false;
                tr.phi_next.resize(feature_count);
                for (int i = 0; i < feature_count; i++) tr.phi_next[i] = static_cast<float>(traj[t+1].phi[i]);
                tr.legal_next = traj[t+1].legal;
            } else {
                tr.terminal = true;
            }
            trans.push_back(std::move(tr));
        }
    }
    int N = static_cast<int>(trans.size());
    int nf = feature_count + A;

    std::vector<float> X(static_cast<size_t>(N) * nf);
    std::vector<float> y(N);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < nf; j++) X[static_cast<size_t>(i)*nf+j] = trans[i].x[j];
        y[i] = trans[i].r;
    }

    auto model = std::make_unique<ExtraTreesModel>();
    for (int it = 0; it < 12; it++) {
        if (it > 0) {
            for (int i = 0; i < N; i++) {
                if (trans[i].terminal) continue;
                float best_q = -1e18f;
                for (int b : trans[i].legal_next) {
                    std::vector<float> xnxt(nf);
                    for (int j = 0; j < feature_count; j++) xnxt[j] = trans[i].phi_next[j];
                    for (int j = 0; j < A; j++) xnxt[feature_count+j] = (j == b) ? 1.0f : 0.0f;
                    best_q = std::max(best_q, model->predict_one(xnxt.data()));
                }
                y[i] = trans[i].r + best_q;
            }
        }
        model->fit(X, y, N, nf, 60, 5, it);
        double t_it = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "fqi iteration " << it << " (" << static_cast<int>(t_it) << "s)\n" << std::flush;
    }

    Params ep; ep.trees = model.get();
    JV ev = evaluate(test, PolicyType::QTrees, ep, workers, "fqi_trees@12", episodes);
    ev["episodes"]          = episodes;
    ev["train_wall_s"]      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["batch_transitions"] = N;
    ev["batch_prior_overrides"] = batch_prior_overrides(trajs);

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "fqi_trees"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    JV evs = JV::array(); evs.push_back(ev);
    out["evals"] = evs; out["train_curve"] = JV::array();
    return out;
}

// --------------------------------------------------------------------- LSPI
static JV run_lspi(const std::vector<Task>& train, const std::vector<Task>& test,
                    int episodes, int workers, double epsilon, const std::string& reward_mode) {
    auto t0 = std::chrono::steady_clock::now();
    auto [trajs, results] = collect_batch(train, episodes, workers, epsilon, reward_mode);

    struct Trans {
        std::vector<double> phi;
        int    act;
        double r;
        bool   terminal;
        std::vector<double> phi2;
        std::vector<int>     legal2;
    };
    std::vector<Trans> trans;
    for (const auto& traj : trajs) {
        for (size_t t = 0; t < traj.size(); t++) {
            Trans tr;
            tr.phi = traj[t].phi;
            tr.act = traj[t].action;
            tr.r   = traj[t].reward;
            if (t + 1 < traj.size()) {
                tr.terminal = false;
                tr.phi2 = traj[t+1].phi;
                tr.legal2 = traj[t+1].legal;
            } else {
                tr.terminal = true;
            }
            trans.push_back(std::move(tr));
        }
    }
    int N = static_cast<int>(trans.size());
    int d = A * feature_count;

    std::vector<double> Wl(A * feature_count, 0.0);

    for (int it = 0; it < 8; it++) {
        std::vector<double> A_mat((size_t)d * d, 0.0);
        std::vector<double> b_vec(d, 0.0);

        for (const auto& tr : trans) {
            int act = tr.act;
            for (int f1 = 0; f1 < feature_count; f1++) {
                for (int f2 = 0; f2 < feature_count; f2++) {
                    int row = act*feature_count + f1;
                    int col = act*feature_count + f2;
                    A_mat[(size_t)col*d + row] += tr.phi[f1] * tr.phi[f2];
                }
            }
            for (int f = 0; f < feature_count; f++) b_vec[act*feature_count+f] += tr.phi[f] * tr.r;

            if (!tr.terminal) {
                int b_act = tr.legal2[0];
                double best_q = -1e18;
                for (int b : tr.legal2) {
                    double q = 0; for (int i = 0; i < feature_count; i++) q += Wl[b*feature_count+i] * tr.phi2[i];
                    if (q > best_q) { best_q = q; b_act = b; }
                }
                for (int f1 = 0; f1 < feature_count; f1++) {
                    for (int f2 = 0; f2 < feature_count; f2++) {
                        int row = act*feature_count + f1;
                        int col = b_act*feature_count + f2;
                        A_mat[(size_t)col*d + row] -= tr.phi[f1] * tr.phi2[f2];
                    }
                }
            }
        }

        for (int i = 0; i < d; i++) A_mat[(size_t)i*d + i] += 1e-3;

        int n = d, nrhs = 1, info;
        std::vector<int> ipiv(d);
        dgesv_(&n, &nrhs, A_mat.data(), &n, ipiv.data(), b_vec.data(), &n, &info);
        if (info != 0) {
            std::cerr << "LSPI dgesv_ failed at iteration " << it << " info=" << info << "\n";
            break;
        }
        Wl = b_vec;

        double t_it = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "lspi iteration " << it << " (" << static_cast<int>(t_it) << "s)\n" << std::flush;
    }

    Params ep; ep.W = Wl;
    JV ev = evaluate(test, PolicyType::QLin, ep, workers, "lspi@8", episodes);
    ev["episodes"]          = episodes;
    ev["train_wall_s"]      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["batch_transitions"] = N;
    ev["batch_prior_overrides"] = batch_prior_overrides(trajs);

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "lspi"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    JV evs = JV::array(); evs.push_back(ev);
    out["evals"] = evs; out["train_curve"] = JV::array();
    return out;
}

// --------------------------------------------------------------------- Actor-Critic family
static constexpr double log_policy_gradient(bool chosen, double probability) {
    return (chosen ? 1.0 : 0.0) - probability;
}

// The log-policy gradient over actions must sum to zero.
static_assert(log_policy_gradient(true, 0.75) + log_policy_gradient(false, 0.25) == 0.0);

static JV run_ac_family(const std::string& algo, const std::vector<Task>& train,
                         const std::vector<Task>& test, int episodes, int workers,
                         double lr_in, double gae_gamma, double gae_lambda,
                         const std::string& reward_mode, const std::string& potential_path,
                         double prior_bonus_init) {
    std::vector<double> W(A * feature_count, 0.0);
    std::vector<double> w(feature_count, 0.0);
    // Starting logit bonus on the checklist's action. beta is then learned
    // like any other weight, so the policy can still move toward or away
    // from the checklist during training.
    double beta = prior_bonus_init;
    double lr   = lr_in > 0 ? lr_in : 0.03;
    double gamma = gae_gamma > 0 ? gae_gamma : 0.99;

    if (algo == "ac_dirichlet") {
        std::mt19937 rng0(42);
        std::gamma_distribution<double> gam(1.0, 1.0);
        std::vector<double> g(A);
        double gsum = 0;
        for (int a = 0; a < A; a++) { g[a] = gam(rng0); gsum += g[a]; }
        for (int a = 0; a < A; a++) W[a*feature_count+0] = std::log(g[a] / gsum);
    }

    PotentialModel pot_model;
    const bool use_potential = algo == "ac_shaped";
    if (use_potential && !pot_model.load(potential_path))
        throw std::runtime_error("Missing or incompatible shaping potential: " + potential_path);
    bool use_gae = (algo == "ac_gae");

    int done = 0;
    auto t0 = std::chrono::steady_clock::now();
    JV log = JV::array(), curve = JV::array();
    std::set<int> ckpts = {episodes/2, episodes};

    while (done < episodes) {
        int nb = std::min(workers, episodes - done);
        Params p; p.W = W; p.beta = beta;
        auto rounds = run_round(train, done, nb, PolicyType::Softmax, p, 0.0, true, reward_mode, 7);

        for (auto& rr : rounds) {
            const auto& traj = rr.traj;
            int T = static_cast<int>(traj.size());
            if (T == 0) continue;

            std::vector<double> rews(T);
            for (int t = 0; t < T; t++) rews[t] = traj[t].reward;
            if (use_potential) {
                std::vector<double> ps(T + 1, 0.0);
                for (int t = 0; t < T; t++) ps[t] = pot_model.eval(traj[t].phi);
                for (int t = 0; t < T; t++) rews[t] += ps[t+1] - ps[t];
            }

            std::vector<double> gW(A * feature_count, 0.0);
            std::vector<double> gw(feature_count, 0.0);
            double gb = 0;

            if (use_gae) {
                std::vector<double> V(T);
                for (int t = 0; t < T; t++) {
                    double v = 0; for (int i = 0; i < feature_count; i++) v += w[i] * traj[t].phi[i];
                    V[t] = v;
                }
                std::vector<double> delta(T);
                for (int t = 0; t < T; t++) {
                    double v_next = (t+1 < T) ? V[t+1] : 0.0;
                    delta[t] = rews[t] + gamma * v_next - V[t];
                }
                std::vector<double> adv(T);
                double running = 0;
                for (int t = T-1; t >= 0; t--) {
                    running = delta[t] + gamma * gae_lambda * running;
                    adv[t] = running;
                }
                std::vector<double> G_ret(T);
                double run = 0;
                for (int t = T-1; t >= 0; t--) { run = rews[t] + gamma * run; G_ret[t] = run; }

                for (int t = 0; t < T; t++) {
                    const auto& phi  = traj[t].phi;
                    const auto& legal = traj[t].legal;
                    int prior = traj[t].prior_action, act = traj[t].action;
                    std::vector<double> z(legal.size());
                    for (size_t j = 0; j < legal.size(); j++) {
                        double dot = 0;
                        for (int i = 0; i < feature_count; i++) dot += W[legal[j]*feature_count+i] * phi[i];
                        z[j] = dot + (legal[j] == prior ? beta : 0.0);
                    }
                    double z_max = *std::max_element(z.begin(), z.end());
                    double zsum = 0;
                    for (auto& zj : z) { zj = std::exp(zj - z_max); zsum += zj; }
                    for (auto& zj : z) zj /= zsum;
                    for (size_t j = 0; j < legal.size(); j++) {
                        double d = log_policy_gradient(legal[j] == act, z[j]) * adv[t];
                        for (int i = 0; i < feature_count; i++) gW[legal[j]*feature_count+i] += d * phi[i];
                        if (legal[j] == prior) gb += d;
                    }
                    for (int i = 0; i < feature_count; i++) gw[i] += (V[t] - G_ret[t]) * phi[i];
                }
            } else {
                std::vector<double> G(T);
                double run = 0;
                for (int t = T-1; t >= 0; t--) { run = rews[t] + gamma * run; G[t] = run; }

                for (int t = 0; t < T; t++) {
                    const auto& phi  = traj[t].phi;
                    const auto& legal = traj[t].legal;
                    int prior = traj[t].prior_action, act = traj[t].action;
                    double v = 0; for (int i = 0; i < feature_count; i++) v += w[i] * phi[i];
                    // reinforce uses G[t] directly (no critic baseline)
                    double adv_t = (algo == "reinforce") ? G[t] : G[t] - v;
                    std::vector<double> z(legal.size());
                    for (size_t j = 0; j < legal.size(); j++) {
                        double dot = 0;
                        for (int i = 0; i < feature_count; i++) dot += W[legal[j]*feature_count+i] * phi[i];
                        z[j] = dot + (legal[j] == prior ? beta : 0.0);
                    }
                    double z_max = *std::max_element(z.begin(), z.end());
                    double zsum = 0;
                    for (auto& zj : z) { zj = std::exp(zj - z_max); zsum += zj; }
                    for (auto& zj : z) zj /= zsum;
                    for (size_t j = 0; j < legal.size(); j++) {
                        double d = log_policy_gradient(legal[j] == act, z[j]) * adv_t;
                        for (int i = 0; i < feature_count; i++) gW[legal[j]*feature_count+i] += d * phi[i];
                        if (legal[j] == prior) gb += d;
                    }
                    if (algo != "reinforce")
                        for (int i = 0; i < feature_count; i++) gw[i] += adv_t * phi[i];
                }
            }

            double n_inv = 1.0 / std::max(1, T);
            for (int i = 0; i < A*feature_count; i++) W[i] += lr * gW[i] * n_inv;
            if (algo != "reinforce")
                for (int i = 0; i < feature_count; i++) w[i] += 0.05 * gw[i] * n_inv;
            beta += 0.03 * gb * n_inv;
        }

        double mean_ret = 0, mean_fit = 0;
        for (auto& rr : rounds) {
            double ret = 0; for (auto& st : rr.traj) ret += st.reward;
            mean_ret += ret; mean_fit += rr.res.fitness_val;
        }
        mean_ret /= nb; mean_fit /= nb;
        done += nb;
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; if (aoe::scoring::legacy_fitness()) cp["mean_fitness"] = mean_fit;
        cp["games"] = training_games(rounds, train, done - nb);
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << algo << " ep " << done << " ret " << mean_ret << progress_label() << batch_progress(rounds, mean_fit)
                  << " beta " << beta << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done) && want_checkpoint_eval(done)) {
            Params ep; ep.W = W; ep.w = w; ep.beta = beta; ep.greedy = true;
            JV ev = evaluate(test, PolicyType::Softmax, ep, workers, algo + "@" + std::to_string(done), done);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: wonders " << ev["wonder_rate"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = algo; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve; out["beta_start"] = prior_bonus_init; out["beta_end"] = beta;
    double wnorm = 0; for (double v : W) wnorm += v*v;
    out["w_norm"] = std::sqrt(wnorm);
    return out;
}

// --------------------------------------------------------------------- baselines
static JV run_prior_baseline(const std::vector<Task>& test, int workers) {
    auto t0 = std::chrono::steady_clock::now();
    Params p;
    JV ev = evaluate(test, PolicyType::Prior, p, workers, "prior@0", 0);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["episodes"] = 0; ev["train_wall_s"] = 0.0;
    JV evs = JV::array(); evs.push_back(ev);
    JV out; out["algo"] = "prior"; out["episodes"] = 0; out["wall_s"] = wall;
    out["evals"] = evs; out["train_curve"] = JV::array();
    return out;
}

static JV run_random_legal(const std::vector<Task>& test, int workers) {
    auto t0 = std::chrono::steady_clock::now();
    Params p;
    JV ev = evaluate(test, PolicyType::Random, p, workers, "random_legal@0", 0);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["episodes"] = 0; ev["train_wall_s"] = 0.0;
    JV evs = JV::array(); evs.push_back(ev);
    JV out; out["algo"] = "random_legal"; out["episodes"] = 0; out["wall_s"] = wall;
    out["evals"] = evs; out["train_curve"] = JV::array();
    return out;
}

} // namespace rl

// --------------------------------------------------------------------- CLI entry point
int run_rl_train(int argc, char** argv) {
    using namespace rl;

    trace_inputs = false;
    checklist_nudge = true;
    training_prior_counts = PriorOverrideCounts{};
    H = 3600.0;
    std::string nudge_arg = "on";
    double prior_bonus_arg = std::nan("");
    std::string algo        = "";
    std::string observations = "v1";
    std::string out_path    = "";
    std::string tasks_path  = AOE2_REVISED_DIR "/../aoe2_cpp/results_v5/tasks_rand1.json";
    std::string test_key    = "test_fast";
    std::string reward_mode;  // default: cpp, or combined with --legacy-fitness
    std::string potential   = AOE2_REVISED_DIR "/../aoe2_cpp/results_v6/potential_coef.json";
    int    episodes  = 128;
    int    workers   = 8;
    int planning_steps = 5, planning_seed = 7100;
    int replay_seed = 7100, replay_capacity = 512, replay_warmup = 32, replay_updates = 4;
    double lr        = -1;
    double eps       = 0.1;
    bool eps_supplied = false;
    double gae_gamma = 0.99;
    double gae_lam   = 0.95;
    double priority_alpha = 0.6, importance_beta = 0.4;
    double sarsa_lambda = 0.8;
    bool gamma_set = false;
    std::string select_key;
    g_select_tasks.clear();
    g_has_selection = false;
    g_final_eval_only = false;

    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i+1 < argc) ? argv[++i] : ""; };
        if      (a == "--algo")          algo        = next();
        else if (a == "--observations")  observations = next();
        else if (a == "--trace-inputs")  trace_inputs = true;
        else if (a == "--out")           out_path    = next();
        else if (a == "--tasks")         tasks_path  = next();
        else if (a == "--test-key")      test_key    = next();
        else if (a == "--reward-mode")   reward_mode = next();
        else if (a == "--potential")     potential   = next();
        else if (a == "--episodes")      episodes    = std::stoi(next());
        else if (a == "--workers")       workers     = std::stoi(next());
        else if (a == "--planning-steps") planning_steps = std::stoi(next());
        else if (a == "--planning-seed") planning_seed = std::stoi(next());
        else if (a == "--replay-seed") replay_seed = std::stoi(next());
        else if (a == "--replay-capacity") replay_capacity = std::stoi(next());
        else if (a == "--replay-warmup") replay_warmup = std::stoi(next());
        else if (a == "--replay-updates") replay_updates = std::stoi(next());
        else if (a == "--priority-alpha") priority_alpha = std::stod(next());
        else if (a == "--importance-beta") importance_beta = std::stod(next());
        else if (a == "--lr")            lr          = std::stod(next());
        else if (a == "--eps") { eps = std::stod(next()); eps_supplied = true; }
        else if (a == "--gamma") {
            gae_gamma = std::stod(next());
            gamma_set = true;
        }
        else if (a == "--gae-lambda")    gae_lam     = std::stod(next());
        else if (a == "--sarsa-lambda")  sarsa_lambda = std::stod(next());
        else if (a == "--horizon")       H           = std::stod(next());
        else if (a == "--checklist-nudge") nudge_arg = next();
        else if (a == "--prior-bonus-init") prior_bonus_arg = std::stod(next());
        else if (a == "--select-key")    select_key  = next();
        else if (a == "--final-eval-only") g_final_eval_only = true;
    }

    if (algo.empty()) {
        std::cerr << "usage: aoe2sim rl_train --algo ALGO [options]\n"
                  << "  ALGO: prior|random_legal|q_tab|dyna_q|sarsa_lin|q_lin|mc_lin|prioritized_replay_lin|fqi_trees|lspi|ac|ac_gae|ac_shaped|ac_dirichlet|reinforce|behavioral_cloning|dagger\n"
                  << "  --episodes N    (default 128)\n"
                  << "  --workers N     (default 8)\n"
                  << "  --planning-steps N  Dyna-Q model updates per transition (default 5)\n"
                  << "  --planning-seed N   Dyna-Q model sampling seed (default 7100)\n"
                  << "  --replay-seed N --replay-capacity N --replay-warmup N --replay-updates N\n"
                  << "  --priority-alpha X --importance-beta X   prioritized replay settings\n"
                  << "  --reward-mode   cpp|cpp_takeback|fitness|combined (default cpp: the engine's milestone\n"
                  << "                  reward, keeping the age rewards on the last step; cpp_takeback is the same\n"
                  << "                  reward as before 23 Dec 2026, whose last step took back two thirds of them;\n"
                  << "                  fitness and combined need --legacy-fitness, which also makes combined the default)\n"
                  << "  --tasks FILE    task JSON\n"
                  << "  --observations v1|v2|v2_priority|v3|v3_priority (default v1)\n"
                  << "  --trace-inputs   record legal actions, the choice, and model scores at each eval decision\n"
                  << "  --horizon S     episode horizon in game seconds (default 3600)\n"
                  << "  --sarsa-lambda L  accumulating trace decay in [0,1] for sarsa_lin (default 0.8)\n"
                  << "  --gamma G       SARSA discount (default 1) or actor–critic GAE discount (default 0.99)\n"
                  << "  --checklist-nudge on|off  head start toward the hand-written checklist (default on):\n"
                  << "                  softmax actors start with a logit bonus on its action; value methods\n"
                  << "                  break score ties in its favour. off: no bonus, uniform tie-breaks\n"
                  << "  --prior-bonus-init B  starting checklist logit bonus for ac|ac_gae|ac_shaped|reinforce|ac_dirichlet\n"
                  << "                  (default 2, ac_dirichlet 0; off forces 0)\n"
                  << "  --select-key K  also play the final policy greedily on the tasks under K (games counted as select)\n"
                  << "  --final-eval-only  evaluate on the test tasks only at the final checkpoint\n"
                  << "  --out FILE      output JSON\n";
        return 1;
    }

    if (nudge_arg != "on" && nudge_arg != "off") {
        std::cerr << "--checklist-nudge must be on or off\n";
        return 1;
    }
    checklist_nudge = nudge_arg == "on";
    static const std::set<std::string> softmax_algos = {"ac", "ac_gae", "ac_shaped", "ac_dirichlet", "reinforce"};
    static const std::set<std::string> no_nudge_algos = {"prior", "random_legal", "random", "behavioral_cloning", "dagger"};
    if (!checklist_nudge && no_nudge_algos.count(algo)) {
        std::cerr << algo << " has no checklist head start to turn off (it plays or imitates the checklist, or ignores it)\n";
        return 1;
    }
    if (!std::isnan(prior_bonus_arg)) {
        if (!softmax_algos.count(algo)) {
            std::cerr << "--prior-bonus-init applies only to ac, ac_gae, ac_shaped, ac_dirichlet and reinforce\n";
            return 1;
        }
        if (!std::isfinite(prior_bonus_arg)) {
            std::cerr << "--prior-bonus-init must be finite\n";
            return 1;
        }
        if (!checklist_nudge && prior_bonus_arg != 0.0) {
            std::cerr << "--checklist-nudge off sets the starting bonus to 0; drop --prior-bonus-init or set it to 0\n";
            return 1;
        }
    }
    const double prior_bonus_init = !std::isnan(prior_bonus_arg) ? prior_bonus_arg
                                    : (!checklist_nudge || algo == "ac_dirichlet") ? 0.0 : 2.0;

    if (reward_mode.empty()) reward_mode = aoe::scoring::legacy_fitness() ? "combined" : "cpp";
    if (reward_mode != "cpp" && reward_mode != "cpp_takeback" && reward_mode != "fitness" && reward_mode != "combined") {
        std::cerr << "--reward-mode must be cpp, cpp_takeback, fitness or combined\n";
        return 1;
    }
    if ((reward_mode == "fitness" || reward_mode == "combined") && !aoe::scoring::legacy_fitness()) {
        std::cerr << "--reward-mode " << reward_mode << " adds the fitness score and needs --legacy-fitness\n";
        return 1;
    }
    const double sarsa_gamma = gamma_set ? gae_gamma : 1.0;
    if (algo == "sarsa_lin" && (!(sarsa_lambda >= 0 && sarsa_lambda <= 1) || !(sarsa_gamma >= 0 && sarsa_gamma <= 1))) {
        std::cerr << "sarsa_lin requires --sarsa-lambda and --gamma in [0,1]\n";
        return 1;
    }

    if (!eps_supplied && (algo == "fqi_trees" || algo == "lspi")) eps = 0.3;
    if (!(eps >= 0.0 && eps <= 1.0)) {
        std::cerr << "--eps must be between 0 and 1\n";
        return 1;
    }
    if (!valid_macro_observation_version(observations)) {
        std::cerr << "Unknown observation version: " << observations << '\n';
        return 1;
    }
    select_observation_schema(observations);
    A = static_cast<int>(macro_action_names().size());
    if (observations != "v1" && algo == "ac_shaped") {
        PotentialModel model;
        if (!model.load(potential)) {
            std::cerr << "ac_shaped with observation " << observations << " requires a " << feature_count
                      << "-input --potential model\n";
            return 1;
        }
    }
    std::vector<Task> train_tasks, test_tasks;
    try {
        train_tasks = load_tasks(tasks_path, "train");
        test_tasks  = load_tasks(tasks_path, test_key);
        if (!select_key.empty()) g_select_tasks = load_tasks(tasks_path, select_key);
    } catch (const std::exception& ex) {
        std::cerr << "Task file error: " << ex.what() << "\n";
        return 1;
    }

    if (workers < 1 || episodes < 1 || train_tasks.empty() || test_tasks.empty()
        || (!select_key.empty() && g_select_tasks.empty())
        || macro_action_names().empty()) {
        std::cerr << "Invalid benchmark budget, task list, or action schema\n";
        return 1;
    }
    A = static_cast<int>(macro_action_names().size());
    MacroEnv::gen_map_size = 120;  // set once; default_civ() is thread_local so no mutex needed

    std::cout << "rl_train algo=" << algo << " episodes=" << episodes
              << " workers=" << workers << " reward=" << reward_mode
              << " obs=" << observations
              << " train=" << train_tasks.size() << " test=" << test_tasks.size() << "\n"
              << std::flush;

    g_final_episodes = episodes;
    JV result;
    static const std::set<std::string> lin_algos = {"sarsa_lin", "q_lin", "mc_lin"};
    static const std::set<std::string> ac_algos  = {"ac", "ac_gae", "ac_shaped", "ac_dirichlet", "reinforce"};

    if (algo == "dyna_q") {
        if (episodes < 1 || workers < 1 || train_tasks.empty() || test_tasks.empty() || observations != "v1" ||
            !std::isfinite(lr) || !std::isfinite(eps) || eps < 0 || eps > 1 ||
            !std::isfinite(gae_gamma) || gae_gamma < 0 || gae_gamma > 1 || planning_steps < 0) {
            std::cerr << "Invalid Dyna-Q settings\n";
            return 1;
        }
        result = run_dyna_q(train_tasks, test_tasks, episodes, workers, lr, eps, gae_gamma,
                            planning_steps, planning_seed, reward_mode);
    } else if (algo == "prioritized_replay_lin") {
        if (episodes < 1 || workers < 1 || train_tasks.empty() || test_tasks.empty() ||
            !std::isfinite(lr) || !std::isfinite(eps) || eps < 0 || eps > 1 ||
            !std::isfinite(gae_gamma) || gae_gamma < 0 || gae_gamma > 1 ||
            replay_capacity < 1 || replay_warmup < 1 || replay_warmup > replay_capacity || replay_updates < 1 ||
            !std::isfinite(priority_alpha) || priority_alpha < 0 ||
            !std::isfinite(importance_beta) || importance_beta < 0 || importance_beta > 1) {
            std::cerr << "Invalid prioritized replay settings\n";
            return 1;
        }
        result = run_prioritized_replay(train_tasks, test_tasks, episodes, workers, lr, eps, gae_gamma, reward_mode,
                                        replay_seed, replay_capacity, replay_warmup, replay_updates,
                                        priority_alpha, importance_beta);
    } else if (algo == "behavioral_cloning" || algo == "dagger") {
        if (episodes < 1 || workers < 1) {
            std::cerr << algo << " requires positive episodes and workers\n";
            return 1;
        }
        result = run_imitation(algo, train_tasks, test_tasks, episodes, workers, lr);
    } else if (algo == "q_tab")
        result = run_q_tab(train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode);
    else if (lin_algos.count(algo))
        result = run_lin(algo, train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode, sarsa_gamma, sarsa_lambda);
    else if (algo == "fqi_trees")
        result = run_fqi_trees(train_tasks, test_tasks, episodes, workers, eps, reward_mode);
    else if (algo == "lspi")
        result = run_lspi(train_tasks, test_tasks, episodes, workers, eps, reward_mode);
    else if (ac_algos.count(algo))
        result = run_ac_family(algo, train_tasks, test_tasks, episodes, workers,
                               lr, gae_gamma, gae_lam, reward_mode, potential, prior_bonus_init);
    else if (algo == "prior")
        result = run_prior_baseline(test_tasks, workers);
    else if (algo == "random_legal" || algo == "random")
        result = run_random_legal(test_tasks, workers);
    else {
        std::cerr << "Unknown algo: " << algo << "\n";
        return 1;
    }

    if (!select_key.empty()) {
        if (!g_has_selection) {
            std::cerr << "--select-key: " << algo << " never reached a final checkpoint evaluation\n";
            return 1;
        }
        result["selection"] = g_selection;
    }
    result["final_eval_only"] = g_final_eval_only;
    result["observation_version"] = observation_version;
    result["A"] = A;
    result["horizon_game_seconds"] = H;
    result["reward_mode"] = reward_mode;
    result["feature_names"] = JV::array();
    for (const char* name : feature_names) result["feature_names"].push_back(JV(name));
    result["feature_scales"] = JV::array();
    for (double scale : feature_scales) result["feature_scales"].push_back(JV(scale));
    result["worker_semantics"] = "owned villagers in WalkResource, Gather, or Return mode targeting the resource kind, or holding resume_resource_id of that kind; active_fishing_ships counts living owned fishing_ship units in fish mode";
    if (algo == "q_tab" || algo == "dyna_q") result["agg_state_version"] = "v1_672";
    if (ac_algos.count(algo) && algo != "reinforce") result["critic_version"] = observation_version;
    JV behavior;
    behavior["algo"] = algo;
    behavior["reward_mode"] = reward_mode;
    behavior["horizon_s"] = H;
    behavior["train_epsilon"] = (algo == "behavioral_cloning" || algo == "dagger" || ac_algos.count(algo)) ? 0.0 : ((algo == "prior") ? 0.0 : ((algo == "random_legal" || algo == "random") ? 1.0 : eps));
    behavior["train_temperature"] = (algo == "dagger" || ac_algos.count(algo)) ? 1.0 : 0.0;
    behavior["eval_epsilon"] = 0.0;
    behavior["eval_temperature"] = 0.0;
    behavior["eval_greedy"] = (algo != "random_legal" && algo != "random");
    behavior["lr"] = lr > 0 ? lr : ((algo == "q_tab" || algo == "dyna_q") ? 0.2 : ((lin_algos.count(algo) || algo == "prioritized_replay_lin") ? 0.02 : ((algo == "behavioral_cloning" || algo == "dagger" || ac_algos.count(algo)) ? 0.03 : 0.0)));
    behavior["gamma"] = algo == "sarsa_lin" ? sarsa_gamma : gae_gamma;
    behavior["gae_lambda"] = gae_lam;
    if (algo == "sarsa_lin") {
        behavior["sarsa_lambda"] = sarsa_lambda;
        behavior["sarsa_traces"] = "accumulating_all_actions";
    }
    behavior["prior_bonus_init"] = ac_algos.count(algo) ? prior_bonus_init : 0.0;
    behavior["checklist_nudge"] = checklist_nudge ? "on" : "off";
    behavior["checklist_tie_break"] =
        no_nudge_algos.count(algo) || ac_algos.count(algo) ? "none" : (checklist_nudge ? "checklist" : "uniform");
    result["training_checklist"] = prior_override_json(training_prior_counts);
    result["behavior_policy"] = std::move(behavior);
    if (trace_inputs) {
        result["action_names"] = JV::array();
        for (const auto& name : macro_action_names()) result["action_names"].push_back(JV(name));
    }

    if (out_path.empty()) {
        std::string dir = tasks_path.substr(0, tasks_path.rfind('/'));
        size_t pos = dir.rfind('/');
        std::string root = pos != std::string::npos ? dir.substr(0, pos) : ".";
        out_path = root + "/results_v6/rl_" + algo + "_cpp.json";
    }
    std::ofstream f(out_path);
    if (!f) {
        std::cerr << "Cannot write output to " << out_path << "\n";
        return 1;
    }
    f << result.dump(2) << "\n";
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
