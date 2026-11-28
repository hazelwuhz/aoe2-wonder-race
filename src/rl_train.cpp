// C++ port of Python analysis/rl_suite.py
// Algorithms: q_tab, sarsa_lin, q_lin, mc_lin, fqi_trees, lspi, ac, ac_gae, ac_shaped, ac_dirichlet

#include "rl_train.hpp"
#include "json.hpp"
#include "policy.hpp"
#include "benchmark_telemetry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// LAPACK (Accelerate framework on macOS) — for LSPI 1809×1809 solve
extern "C" {
    void dgesv_(int* n, int* nrhs, double* a, int* lda, int* ipiv, double* b, int* ldb, int* info);
}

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
            std::ostringstream tmp;
            tmp << std::setprecision(17) << d_;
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
static const char* observation_version = "v1";
static bool trace_inputs = false;
static std::ofstream training_trace;
static int training_seed_offset = 0;
static const std::vector<const char*> feature_names_v1 = {
    "intercept", "food_stock_over_500", "wood_stock_over_500", "gold_stock_over_500", "stone_stock_over_500",
    "villagers_over_60", "free_pop_over_10", "dark", "feudal", "castle", "imperial", "elapsed_fraction",
    "hunt_workers_over_10", "berry_workers_over_8", "wood_workers_over_20", "gold_workers_over_10",
    "farm_workers_over_15", "farms_over_10", "has_lumber_camp", "has_mill", "has_mining_camp",
    "has_barracks", "loom", "tc_queue_nonempty", "tc_queued_age", "idle_villagers_over_10", "economy_priority"
};
static std::vector<const char*> feature_names = feature_names_v1;
static int feature_count = static_cast<int>(feature_names.size());

static void select_observation_v2() {
    observation_version = "v2";
    feature_names[12] = "sheep_workers";
    feature_names[18] = "completed_lumber_camps";
    feature_names[19] = "completed_mills";
    feature_names[20] = "completed_mining_camps";
    feature_names[21] = "completed_barracks";
    feature_names[23] = "busy_town_centers";
    feature_names.pop_back();
    for (const char* name : {"boar_workers", "deer_workers", "stone_workers", "shore_fish_workers",
                             "active_fishing_ships", "completed_town_centers"})
        feature_names.push_back(name);
    feature_count = static_cast<int>(feature_names.size());
}

static std::vector<double> observation(MacroEnv& env) {
    auto values = macro_features(env);
    if (feature_count == static_cast<int>(feature_names_v1.size())) return values;
    auto& sim = env.sim;
    std::fill(values.begin() + 18, values.begin() + 22, 0.0);
    int towns = 0;
    int active_ships = 0;
    for (int id : sim.world.buildings.order) {
        const auto* b = sim.world.buildings.get(id);
        if (!b || b->owner != 1 || !b->complete()) continue;
        if (b->kind == "lumber_camp") ++values[18];
        else if (b->kind == "mill") ++values[19];
        else if (b->kind == "mining_camp") ++values[20];
        else if (b->kind == "barracks") ++values[21];
        else if (b->kind == "town_center") ++towns;
    }
    for (int id : sim.units.order) {
        const auto* u = sim.units.get(id);
        if (u && u->owner == 1 && u->hp > 0 && u->kind == "fishing_ship" && u->mode == "fish")
            ++active_ships;
    }
    values[12] = sim.workers_on(1, {"sheep"});
    // The simulator currently runs one production queue per player. Only its
    // owning completed Town Center can be counted as busy.
    const Building* town = sim.tc(1);
    values[23] = town && town->complete() && !sim.players[1].queue.empty() ? 1 : 0;
    if (!values[23]) values[24] = 0;
    values.pop_back();
    values.push_back(sim.workers_on(1, {"boar"}));
    values.push_back(sim.workers_on(1, {"deer"}));
    values.push_back(sim.workers_on(1, {"stone"}));
    values.push_back(sim.workers_on(1, {"fish"}));
    values.push_back(active_ships);
    values.push_back(towns);
    return values;
}
static int action_count = 0; // Set from the loaded action schema before starting workers.
static constexpr int    S  = 672;     // agg state space: 4×7×2×6×2
static constexpr double H  = 3600.0;  // horizon (seconds)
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
};

struct EpResult {
    double wonder      = -1;
    int    age         = 0;
    double wonder_prog = 0;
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
    double fitness_val = 0;
    double wall_s      = 0;
};

// Policy type enum
enum class PolicyType { Prior, Random, QTab, QLin, QTrees, Softmax };

struct ExtraTreesModel;  // forward

struct Params {
    std::vector<double>  Q;      // q_tab:  S*action_count
    std::vector<double>  W;      // lin/ac: action_count*feature_count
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

static JV numbers(const std::vector<double>& values) {
    JV array = JV::array();
    for (double value : values) array.push_back(JV(value));
    return array;
}

static JV save_policy(PolicyType kind, const Params& params) {
    JV model;
    model["kind"] = static_cast<int>(kind);
    model["observation_version"] = observation_version;
    model["action_names"] = JV::array();
    for (const auto& name : macro_action_names()) model["action_names"].push_back(JV(name));
    model["q"] = numbers(params.Q);
    model["weights"] = numbers(params.W);
    model["critic_weights"] = numbers(params.w);
    model["beta"] = params.beta;
    if (params.trees) {
        model["forest"] = JV::array();
        for (const ExtraTree& tree : params.trees->trees) {
            JV nodes = JV::array();
            for (const auto& node : tree.nodes) {
                JV row;
                row["feature"] = node.feature;
                row["threshold"] = static_cast<double>(node.threshold);
                row["value"] = static_cast<double>(node.leaf_val);
                row["left"] = node.left;
                row["right"] = node.right;
                nodes.push_back(row);
            }
            model["forest"].push_back(nodes);
        }
    }
    return model;
}

static PolicyType load_policy(const std::string& file, Params& params, ExtraTreesModel& forest) {
    const Json document = load_json_file(file);
    const Json& model = document["model"];
    if (model.str("observation_version") != observation_version)
        throw std::runtime_error("checkpoint observation version differs");
    const auto& names = macro_action_names();
    if (model["action_names"].a.size() != names.size()) throw std::runtime_error("checkpoint action schema differs");
    for (size_t i = 0; i < names.size(); ++i)
        if (model["action_names"].a[i].s != names[i]) throw std::runtime_error("checkpoint action schema differs");
    const int code = model.inum("kind", -1);
    if (code < 0 || code > static_cast<int>(PolicyType::Softmax)) throw std::runtime_error("unknown checkpoint policy");
    const auto kind = static_cast<PolicyType>(code);
    for (const Json& value : model["q"].a) params.Q.push_back(value.n);
    for (const Json& value : model["weights"].a) params.W.push_back(value.n);
    for (const Json& value : model["critic_weights"].a) params.w.push_back(value.n);
    params.beta = model.num("beta");
    if ((kind == PolicyType::QTab && params.Q.size() != static_cast<size_t>(S * action_count))
        || ((kind == PolicyType::QLin || kind == PolicyType::Softmax)
            && params.W.size() != static_cast<size_t>(feature_count * action_count)))
        throw std::runtime_error("checkpoint parameter dimensions differ");
    if (kind == PolicyType::QTrees) {
        const auto& trees = model["forest"].a;
        if (trees.empty()) throw std::runtime_error("checkpoint forest is empty");
        const int features = feature_count + action_count;
        forest.n_features = features;
        for (const Json& serialized : trees) {
            ExtraTree tree;
            tree.n_features = features;
            if (serialized.a.empty()) throw std::runtime_error("checkpoint has an empty tree");
            for (const Json& row : serialized.a) {
                const int feature = row.inum("feature", -1);
                const int left = row.inum("left", -1), right = row.inum("right", -1);
                const int index = static_cast<int>(tree.nodes.size());
                const int size = static_cast<int>(serialized.a.size());
                if (feature >= features || (feature >= 0 &&
                    (left <= index || right <= index || left >= size || right >= size)))
                    throw std::runtime_error("checkpoint has an invalid tree node");
                tree.nodes.push_back({feature, static_cast<float>(row.num("threshold")),
                    static_cast<float>(row.num("value")), left, right});
            }
            forest.trees.push_back(std::move(tree));
        }
        params.trees = &forest;
    }
    return kind;
}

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

static EpResult extract_result(const MacroEnv& env, double wall) {
    EpResult r;
    const Player& p = env.sim.players[1];
    r.wonder    = p.wonder_done_at;
    r.age       = age_to_int(p.age);
    for (int i = 0; i < 4; i++) r.stock[i]   = p.stock[i];
    for (int i = 0; i < 4; i++) r.gathered[i] = p.gathered[i];
    r.techs           = static_cast<int>(p.techs.size());
    r.map_explored    = p.fog.explored_fraction();
    r.villager_deaths = p.villager_deaths;

    for (int id : env.sim.world.buildings.order) {
        const Building* b = env.sim.world.buildings.get(id);
        if (!b || b->owner != 1) continue;
        if (b->kind == "wonder")
            r.wonder_prog = std::max(r.wonder_prog, b->progress);
        r.n_buildings++;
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

    if (env.sim.measure_gathering) {
        for (const auto& [name, value] : evaluation_telemetry(env.sim, env.horizon))
            r.telemetry[name] = value ? JV(*value) : JV(nullptr);
    }
    r.wall_s     = wall;
    r.fitness_val = compute_fitness(r);
    return r;
}

static int choose_action(PolicyType kind, const Params& params, const std::vector<double>& phi,
                          const std::vector<int>& legal, int prior, std::mt19937& rng, double eps) {
    if (kind != PolicyType::Prior && eps > 0 &&
        std::uniform_real_distribution<>(0, 1)(rng) < eps)
        return legal[std::uniform_int_distribution<size_t>(0, legal.size()-1)(rng)];

    if (kind == PolicyType::Random)
        return legal[std::uniform_int_distribution<size_t>(0, legal.size()-1)(rng)];
    if (kind == PolicyType::Prior)
        return prior;

    if (kind == PolicyType::QTab) {
        int s = agg_state(phi);
        double best = -1e18;
        for (int a : legal) best = std::max(best, params.Q[s*action_count+a]);
        bool prior_legal = std::find(legal.begin(), legal.end(), prior) != legal.end();
        if (prior_legal && params.Q[s*action_count+prior] >= best - 1e-12) return prior;
        int best_a = legal[0]; double best_v = -1e18;
        for (int a : legal) if (params.Q[s*action_count+a] > best_v) { best_v = params.Q[s*action_count+a]; best_a = a; }
        return best_a;
    }

    if (kind == PolicyType::QLin) {
        double best = -1e18;
        for (int a : legal) {
            double q = 0;
            for (int i = 0; i < feature_count; i++) q += params.W[a*feature_count+i] * phi[i];
            best = std::max(best, q);
        }
        bool prior_legal = std::find(legal.begin(), legal.end(), prior) != legal.end();
        if (prior_legal) {
            double qp = 0; for (int i = 0; i < feature_count; i++) qp += params.W[prior*feature_count+i] * phi[i];
            if (qp >= best - 1e-12) return prior;
        }
        int best_a = legal[0]; double best_v = -1e18;
        for (int a : legal) {
            double q = 0; for (int i = 0; i < feature_count; i++) q += params.W[a*feature_count+i] * phi[i];
            if (q > best_v) { best_v = q; best_a = a; }
        }
        return best_a;
    }

    if (kind == PolicyType::QTrees) {
        int best_j = 0; float best_q = -1e18f;
        int prior_j = -1;
        for (size_t j = 0; j < legal.size(); j++) {
            std::vector<float> x(feature_count + action_count);
            for (int i = 0; i < feature_count; i++) x[i] = static_cast<float>(phi[i]);
            for (int i = 0; i < action_count; i++) x[feature_count+i] = (i == legal[j]) ? 1.0f : 0.0f;
            float q = params.trees->predict_one(x.data());
            if (q > best_q) { best_q = q; best_j = static_cast<int>(j); }
            if (legal[j] == prior) {
                prior_j = static_cast<int>(j);
            }
        }
        if (prior_j >= 0) {
            std::vector<float> xp(feature_count + action_count);
            for (int i = 0; i < feature_count; i++) xp[i] = static_cast<float>(phi[i]);
            for (int i = 0; i < action_count; i++) xp[feature_count+i] = (i == prior) ? 1.0f : 0.0f;
            float qp = params.trees->predict_one(xp.data());
            if (qp >= best_q - 1e-9f) return prior;
        }
        return legal[best_j];
    }

    if (kind == PolicyType::Softmax) {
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
    return prior;
}

static std::pair<std::vector<Step>, EpResult>
run_episode(const Task& task, PolicyType kind, const Params& params, double eps,
            uint64_t seed, bool record, const std::string& reward_mode, bool evaluation) {
    auto t0 = std::chrono::steady_clock::now();
    // default_civ() is thread_local (model.hpp:344), so no mutex needed for parallel construction.
    // gen_map_size is set once in run_rl_train before any threads start.
    default_civ() = task.civ;
    std::string named = task.map == "gen" ? "" : task.map;
    auto env = std::make_unique<MacroEnv>(task.seed, H, 0.5, false, k_mech, named, 1);
    env->enable_wonder(H);
    env->sim.measure_gathering = evaluation || training_trace.is_open();

    std::mt19937_64 rng64(seed);
    std::mt19937    rng(static_cast<uint32_t>(rng64()));

    std::vector<Step> traj;
    std::vector<int> act_counts(action_count, 0);
    while (!ep_done(*env)) {
        auto phi   = observation(*env);
        const double time = env->sim.time;
        auto legal = env->legal_indices();
        int  prior = env->prior_index();
        int  act   = choose_action(kind, params, phi, legal, prior, rng, eps);
        if (act >= 0 && act < action_count) act_counts[act]++;
        const double r = env->step(act);
        if (record) {
            double step_r = (reward_mode == "fitness") ? 0.0 : r;
            traj.push_back({std::move(phi), std::move(legal), prior, act, step_r, time});
        }
    }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EpResult res = extract_result(*env, wall);
    res.action_counts = act_counts;

    if (record && !traj.empty() && (reward_mode == "fitness" || reward_mode == "combined"))
        traj.back().reward += res.fitness_val;

    return {traj, res};
}

struct RoundResult {
    std::vector<Step> traj;
    EpResult res;
};

static std::vector<RoundResult>
run_round(const std::vector<Task>& train, int done, int nb, PolicyType kind,
          const Params& params, double eps, bool record, const std::string& reward_mode,
          int seed_base, bool evaluation = false) {
    std::vector<RoundResult> results(nb);
    std::vector<std::exception_ptr> failures(nb);
    std::vector<std::thread> threads(nb);
    for (int i = 0; i < nb; i++) {
        const Task& task = train[(done + i) % train.size()];
        uint64_t seed = static_cast<uint64_t>(seed_base) + done + i + (evaluation ? 0 : training_seed_offset);
        threads[i] = std::thread([&, i, task, seed]() {
            try {
                auto [traj, res] = run_episode(task, kind, params, eps, seed, record, reward_mode, evaluation);
                results[i].traj = std::move(traj);
                results[i].res = std::move(res);
            } catch (...) {
                failures[i] = std::current_exception();
            }
        });
    }
    for (auto& t : threads) t.join();
    for (int i = 0; i < nb; ++i) {
        if (!failures[i]) continue;
        const Task& task = train[(done + i) % train.size()];
        try {
            std::rethrow_exception(failures[i]);
        } catch (const std::exception& error) {
            throw std::runtime_error(task.map + "@" + std::to_string(task.seed) + ": " + error.what());
        }
    }
    if (!evaluation && training_trace.is_open()) {
        for (int i = 0; i < nb; ++i) {
            const Task& task = train[(done + i) % train.size()];
            const RoundResult& result = results[i];
            JV row;
            row["episode"] = done + i;
            row["map"] = task.map;
            row["seed"] = task.seed;
            row["civ"] = task.civ;
            row["fitness"] = result.res.fitness_val;
            row["wonder"] = result.res.wonder >= 0 ? JV(result.res.wonder) : JV(nullptr);
            row["telemetry"] = result.res.telemetry;
            row["decisions"] = JV::array();
            for (const Step& step : result.traj) {
                JV decision;
                decision["time"] = step.time;
                decision["action"] = step.action;
                decision["prior"] = step.prior_action;
                decision["reward"] = step.reward;
                decision["inputs"] = numbers(step.phi);
                decision["legal"] = JV::array();
                for (int action : step.legal) decision["legal"].push_back(JV(action));
                row["decisions"].push_back(decision);
            }
            training_trace << row.dump() << '\n';
        }
        training_trace.flush();
        if (!training_trace) throw std::runtime_error("failed writing training trace");
    }
    return results;
}

static JV evaluate(const std::vector<Task>& test, PolicyType kind, const Params& eval_params,
                   int workers = 8) {
    Params ep = eval_params;
    ep.greedy = true;
    int n = static_cast<int>(test.size());
    std::vector<RoundResult> all_res;
    for (int done = 0; done < n; ) {
        int nb = std::min(workers, n - done);
        auto batch = run_round(test, done, nb, kind, ep, 0.0, trace_inputs, "cpp", 1000, true);
        for (auto& r : batch) all_res.push_back(std::move(r));
        done += nb;
    }

    double sum_fit = 0;
    int n_wonder = 0, n_castle = 0, n_imperial = 0;
    double sum_wt = 0;
    int n_wt = 0;
    JV games = JV::array();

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
        g["fitness"]         = r.fitness_val;
        g["wonder"]          = (r.wonder >= 0) ? JV(r.wonder) : JV(nullptr);
        g["age"]             = r.age;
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
        if (trace_inputs) {
            JV decisions = JV::array();
            for (const auto& step : all_res[i].traj) {
                JV row;
                row["time"] = step.time;
                row["action"] = step.action;
                row["prior"] = step.prior_action;
                row["inputs"] = JV::array();
                for (double value : step.phi) row["inputs"].push_back(JV(value));
                row["legal"] = JV::array();
                for (int action : step.legal) row["legal"].push_back(JV(action));
                decisions.push_back(row);
            }
            g["decisions"] = std::move(decisions);
        }
        games.push_back(g);
    }

    JV ev;
    ev["fitness"]       = sum_fit / n;
    ev["wonder_rate"]   = static_cast<double>(n_wonder) / n;
    ev["wonder_time"]   = n_wt > 0 ? JV(sum_wt / n_wt) : JV(nullptr);
    ev["castle_rate"]   = static_cast<double>(n_castle) / n;
    ev["imperial_rate"] = static_cast<double>(n_imperial) / n;
    ev["games"]         = games;
    return ev;
}

// --------------------------------------------------------------------- Q-table
static JV run_q_tab(const std::vector<Task>& train, const std::vector<Task>& test,
                    int episodes, int workers, double lr, double eps,
                    const std::string& reward_mode) {
    std::vector<double> Q(S * action_count, 0.0);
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
                    for (int b : traj[t+1].legal) best = std::max(best, Q[s2*action_count+b]);
                    target = r + best;
                }
                Q[s*action_count+a] += alpha * (target - Q[s*action_count+a]);
            }
        }

        double mean_ret = 0, mean_fit = 0;
        for (auto& rr : rounds) {
            double ret = 0; for (auto& st : rr.traj) ret += st.reward;
            mean_ret += ret; mean_fit += rr.res.fitness_val;
        }
        mean_ret /= nb; mean_fit /= nb;
        done += nb;
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; cp["mean_fitness"] = mean_fit;
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "q_tab ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.Q = Q;
            JV ev = evaluate(test, PolicyType::QTab, ep, workers);
            ev["episodes"]     = done;
            ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
        }
    }

    int visited = 0;
    for (int s = 0; s < S; s++)
        for (int a = 0; a < action_count; a++) if (std::abs(Q[s*action_count+a]) > 0) { visited++; break; }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "q_tab"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve; out["states_visited"] = visited;
    Params saved; saved.Q = std::move(Q);
    out["model"] = save_policy(PolicyType::QTab, saved);
    return out;
}

// --------------------------------------------------------------------- linear Q-family
static JV run_lin(const std::string& algo, const std::vector<Task>& train,
                  const std::vector<Task>& test, int episodes, int workers,
                  double lr, double eps, const std::string& reward_mode) {
    std::vector<double> W(action_count * feature_count, 0.0);
    double alpha = lr > 0 ? lr : 0.02;
    double lam   = 0.8;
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
                std::vector<double> z(action_count * feature_count, 0.0);
                for (size_t t = 0; t < traj.size(); t++) {
                    int a = traj[t].action;
                    const auto& phi = traj[t].phi;
                    double q = 0; for (int i = 0; i < feature_count; i++) q += W[a*feature_count+i] * phi[i];
                    double nxt = 0;
                    if (t + 1 < traj.size()) {
                        const auto& phi2  = traj[t+1].phi;
                        const auto& leg2  = traj[t+1].legal;
                        int a2 = traj[t+1].action;
                        if (algo == "sarsa_lin") {
                            for (int i = 0; i < feature_count; i++) nxt += W[a2*feature_count+i] * phi2[i];
                        } else {
                            for (int b : leg2) {
                                double qb = 0; for (int i = 0; i < feature_count; i++) qb += W[b*feature_count+i] * phi2[i];
                                nxt = std::max(nxt, qb);
                            }
                        }
                    }
                    double delta = traj[t].reward + nxt - q;
                    if (algo == "sarsa_lin") {
                        for (int i = 0; i < feature_count; i++) z[a*feature_count+i] = z[a*feature_count+i] * lam + phi[i];
                        for (int ai = 0; ai < action_count*feature_count; ai++) W[ai] += alpha * delta * z[ai];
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
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; cp["mean_fitness"] = mean_fit;
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << algo << " ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.W = W;
            JV ev = evaluate(test, PolicyType::QLin, ep, workers);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = algo; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve;
    Params saved; saved.W = std::move(W);
    out["model"] = save_policy(PolicyType::QLin, saved);
    return out;
}

// --------------------------------------------------------------------- batch collection
static std::pair<std::vector<std::vector<Step>>, std::vector<EpResult>>
collect_batch(const std::vector<Task>& train, int n_episodes, int workers,
              const std::string& reward_mode) {
    Params p;
    std::vector<std::vector<Step>> trajs;
    std::vector<EpResult>          results;
    int done = 0;
    while (done < n_episodes) {
        int nb = std::min(workers, n_episodes - done);
        auto rounds = run_round(train, done, nb, PolicyType::Prior, p, 0.3, true, reward_mode, 500);
        for (auto& rr : rounds) {
            trajs.push_back(std::move(rr.traj));
            results.push_back(rr.res);
        }
        done += nb;
        std::cout << "batch ep " << done << "\n" << std::flush;
    }
    return {trajs, results};
}

// --------------------------------------------------------------------- FQI
static JV run_fqi_trees(const std::vector<Task>& train, const std::vector<Task>& test,
                         int episodes, int workers, const std::string& reward_mode) {
    auto t0 = std::chrono::steady_clock::now();
    auto [trajs, results] = collect_batch(train, episodes, workers, reward_mode);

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
            tr.x.resize(feature_count + action_count);
            for (int i = 0; i < feature_count; i++) tr.x[i] = static_cast<float>(traj[t].phi[i]);
            for (int i = 0; i < action_count; i++) tr.x[feature_count+i] = (i == traj[t].action) ? 1.0f : 0.0f;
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
    int nf = feature_count + action_count;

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
                    for (int j = 0; j < action_count; j++) xnxt[feature_count+j] = (j == b) ? 1.0f : 0.0f;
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
    JV ev = evaluate(test, PolicyType::QTrees, ep, workers);
    ev["episodes"]          = episodes;
    ev["train_wall_s"]      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["batch_transitions"] = N;

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "fqi_trees"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    JV evs = JV::array(); evs.push_back(ev);
    out["evals"] = evs; out["train_curve"] = JV::array();
    out["model"] = save_policy(PolicyType::QTrees, ep);
    return out;
}

// --------------------------------------------------------------------- LSPI
static JV run_lspi(const std::vector<Task>& train, const std::vector<Task>& test,
                    int episodes, int workers, const std::string& reward_mode) {
    auto t0 = std::chrono::steady_clock::now();
    auto [trajs, results] = collect_batch(train, episodes, workers, reward_mode);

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
    int d = action_count * feature_count;

    std::vector<double> Wl(action_count * feature_count, 0.0);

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
    JV ev = evaluate(test, PolicyType::QLin, ep, workers);
    ev["episodes"]          = episodes;
    ev["train_wall_s"]      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["batch_transitions"] = N;

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "lspi"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    JV evs = JV::array(); evs.push_back(ev);
    out["evals"] = evs; out["train_curve"] = JV::array();
    out["model"] = save_policy(PolicyType::QLin, ep);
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
                         const std::string& reward_mode, const std::string& potential_path) {
    std::vector<double> W(action_count * feature_count, 0.0);
    std::vector<double> w(feature_count, 0.0);
    double beta = 2.0;
    double lr   = lr_in > 0 ? lr_in : 0.03;
    double gamma = gae_gamma > 0 ? gae_gamma : 0.99;

    if (algo == "ac_dirichlet") {
        beta = 0.0;
        std::mt19937 rng0(42);
        std::gamma_distribution<double> gam(1.0, 1.0);
        std::vector<double> g(action_count);
        double gsum = 0;
        for (int a = 0; a < action_count; a++) { g[a] = gam(rng0); gsum += g[a]; }
        for (int a = 0; a < action_count; a++) W[a*feature_count+0] = std::log(g[a] / gsum);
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

            std::vector<double> gW(action_count * feature_count, 0.0);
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
            for (int i = 0; i < action_count*feature_count; i++) W[i] += lr * gW[i] * n_inv;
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
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; cp["mean_fitness"] = mean_fit;
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << algo << " ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " beta " << beta << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.W = W; ep.beta = beta; ep.greedy = true;
            JV ev = evaluate(test, PolicyType::Softmax, ep, workers);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = algo; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve; out["beta_end"] = beta;
    double wnorm = 0; for (double v : W) wnorm += v*v;
    out["w_norm"] = std::sqrt(wnorm);
    Params saved; saved.W = std::move(W); saved.w = std::move(w); saved.beta = beta;
    out["model"] = save_policy(PolicyType::Softmax, saved);
    return out;
}

// --------------------------------------------------------------------- random-legal baseline
static JV run_baseline(const std::string& algo, const std::vector<Task>& test, int workers) {
    auto t0 = std::chrono::steady_clock::now();
    Params p;
    JV ev = evaluate(test, algo == "prior" ? PolicyType::Prior : PolicyType::Random, p, workers);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ev["episodes"] = 0; ev["train_wall_s"] = 0.0;
    JV evs = JV::array(); evs.push_back(ev);
    JV out; out["algo"] = algo; out["episodes"] = 0; out["wall_s"] = wall;
    out["evals"] = evs; out["train_curve"] = JV::array();
    out["model"] = save_policy(algo == "prior" ? PolicyType::Prior : PolicyType::Random, p);
    return out;
}

} // namespace rl

// --------------------------------------------------------------------- CLI entry point
int run_rl_train(int argc, char** argv) {
    using namespace rl;

    std::string algo        = "";
    std::string observations = "v1";
    std::string out_path    = "";
    std::string model_in;
    std::string trace_path;
    std::string tasks_path  = AOE2_REVISED_DIR "/../aoe2_cpp/results_v5/tasks_rand1.json";
    std::string test_key    = "test_fast";
    std::string reward_mode = "combined";
    std::string potential   = AOE2_REVISED_DIR "/../aoe2_cpp/results_v6/potential_coef.json";
    int    episodes  = 128;
    int    workers   = 8;
    double lr        = -1;
    double eps       = 0.1;
    double gae_gamma = 0.99;
    double gae_lam   = 0.95;

    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i+1 < argc) ? argv[++i] : ""; };
        if      (a == "--algo")          algo        = next();
        else if (a == "--observations")  observations = next();
        else if (a == "--trace-inputs")  trace_inputs = true;
        else if (a == "--training-trace") trace_path = next();
        else if (a == "--model-in")      model_in = next();
        else if (a == "--training-seed-offset") training_seed_offset = std::stoi(next());
        else if (a == "--out")           out_path    = next();
        else if (a == "--tasks")         tasks_path  = next();
        else if (a == "--test-key")      test_key    = next();
        else if (a == "--reward-mode")   reward_mode = next();
        else if (a == "--potential")     potential   = next();
        else if (a == "--episodes")      episodes    = std::stoi(next());
        else if (a == "--workers")       workers     = std::stoi(next());
        else if (a == "--lr")            lr          = std::stod(next());
        else if (a == "--eps")           eps         = std::stod(next());
        else if (a == "--gamma")         gae_gamma   = std::stod(next());
        else if (a == "--gae-lambda")    gae_lam     = std::stod(next());
    }

    if (algo.empty()) {
        std::cerr << "usage: aoe2sim rl_train --algo ALGO [options]\n"
                  << "  ALGO: q_tab|sarsa_lin|q_lin|mc_lin|fqi_trees|lspi|ac|ac_gae|ac_shaped|ac_dirichlet\n"
                  << "  --episodes N    (default 128)\n"
                  << "  --workers N     (default 8)\n"
                  << "  --reward-mode   cpp|fitness|combined (default combined)\n"
                  << "  --tasks FILE    task JSON\n"
                  << "  --observations v1|v2 (default v1)\n"
                  << "  --trace-inputs   save observation and action at each evaluation decision\n"
                  << "  --out FILE      output JSON\n";
        return 1;
    }

    if (observations == "v2") select_observation_v2();
    else if (observations != "v1") {
        std::cerr << "Unknown observation version: " << observations << '\n';
        return 1;
    }
    if (algo == "ac_shaped" && model_in.empty()) {
        PotentialModel model;
        if (!model.load(potential)) {
            std::cerr << "ac_shaped requires a compatible --potential model (" << feature_count
                      << " inputs): " << potential << '\n';
            return 1;
        }
    }
    std::vector<Task> train_tasks, test_tasks;
    try {
        train_tasks = load_tasks(tasks_path, "train");
        test_tasks  = load_tasks(tasks_path, test_key);
    } catch (const std::exception& ex) {
        std::cerr << "Task file error: " << ex.what() << "\n";
        return 1;
    }

    if (workers < 1 || episodes < 1 || training_seed_offset < 0 ||
        (model_in.empty() && train_tasks.empty()) || test_tasks.empty()
        || macro_action_names().empty()) {
        std::cerr << "Invalid benchmark budget, task list, or action schema\n";
        return 1;
    }
    action_count = static_cast<int>(macro_action_names().size());
    MacroEnv::gen_map_size = 120;  // set once; default_civ() is thread_local so no mutex needed

    std::cout << "rl_train algo=" << algo << " episodes=" << episodes
              << " workers=" << workers << " reward=" << reward_mode
              << " train=" << train_tasks.size() << " test=" << test_tasks.size() << "\n"
              << std::flush;

    JV result;
    static const std::set<std::string> lin_algos = {"sarsa_lin", "q_lin", "mc_lin"};
    static const std::set<std::string> ac_algos  = {"ac", "ac_gae", "ac_shaped", "ac_dirichlet", "reinforce"};

    if (!trace_path.empty() && model_in.empty()) {
        training_trace.open(trace_path);
        if (!training_trace) throw std::runtime_error("cannot open training trace " + trace_path);
    }

    if (!model_in.empty()) {
        Params params;
        ExtraTreesModel forest;
        const auto kind = load_policy(model_in, params, forest);
        result["algo"] = algo;
        result["episodes"] = 0;
        result["loaded_model"] = model_in;
        result["evals"] = JV::array();
        result["evals"].push_back(evaluate(test_tasks, kind, params, workers));
    } else if (algo == "q_tab")
        result = run_q_tab(train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode);
    else if (lin_algos.count(algo))
        result = run_lin(algo, train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode);
    else if (algo == "fqi_trees")
        result = run_fqi_trees(train_tasks, test_tasks, episodes, workers, reward_mode);
    else if (algo == "lspi")
        result = run_lspi(train_tasks, test_tasks, episodes, workers, reward_mode);
    else if (ac_algos.count(algo))
        result = run_ac_family(algo, train_tasks, test_tasks, episodes, workers,
                               lr, gae_gamma, gae_lam, reward_mode, potential);
    else if (algo == "random_legal" || algo == "prior")
        result = run_baseline(algo, test_tasks, workers);
    else {
        std::cerr << "Unknown algo: " << algo << "\n";
        return 1;
    }

    result["observation_version"] = observation_version;
    result["action_count"] = action_count;
    result["horizon_game_seconds"] = H;
    result["reward_mode"] = reward_mode;
    result["worker_count"] = workers;
    result["training_seed_offset"] = training_seed_offset;
    result["optimizer_lr_override"] = lr;
    result["epsilon"] = eps;
    result["gamma"] = gae_gamma;
    result["gae_lambda"] = gae_lam;
    result["feature_names"] = JV::array();
    for (const char* name : feature_names) result["feature_names"].push_back(JV(name));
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
    f.close();
    if (!f) throw std::runtime_error("failed writing " + out_path);
    std::cout << "Wrote " << out_path << "\n";
    return 0;
}
