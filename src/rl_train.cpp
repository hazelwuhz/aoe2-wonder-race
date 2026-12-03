#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
// C++ port of Python analysis/rl_suite.py
// Algorithms: q_tab, sarsa_lin, q_lin, mc_lin, fqi_trees, lspi, ac, ac_gae, ac_shaped, ac_dirichlet

#include "rl_train.hpp"
#include "action_trace.hpp"
#include "json.hpp"
#include "policy.hpp"
#include "search_space.hpp"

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
static std::vector<const char*> feature_names = macro_observation_names("v1");
static std::vector<double> feature_scales = macro_observation_scales("v1");
static int feature_count = static_cast<int>(feature_names.size());
static double H = 3600.0;       // training horizon (seconds)
static double eval_H = 3600.0;  // held-out evaluation horizon (seconds; defaults to H)
static int rl_players = 1;
static int rl_player_side = 1;
static bool rl_opp_vec_set = false;
static std::array<double, NCOORD> rl_opp_vec{};

static bool load_vec_file(const std::string& path, std::array<double, NCOORD>& out) {
    std::ifstream in(path);
    if (!in) return false;
    start_vector(out.data());
    for (int i = 0; i < NCOORD; ++i) {
        if (!(in >> out[i])) break;
        if (in.peek() == ',') in.get();
        out[i] = clip_coord(i, out[i]);
    }
    return true;
}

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
static double compute_fitness(const EpResult& r, double horizon_s = -1.0) {
    const double h = (horizon_s > 0.0) ? horizon_s : H;
    if (r.wonder >= 0) return 1.0 + (h - r.wonder) / h;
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

static EpResult extract_result(const MacroEnv& env, double wall, double horizon_s = -1.0) {
    EpResult r;
    const int pid = env.pol.player;
    const Player& p = env.sim.players[pid];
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
        if (!b || b->owner != pid) continue;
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
        if (v && v->owner == pid) r.villagers++;
    }

    // Villager mode time fractions (summed over all owned villagers, then normalized)
    double total_vt = 0;
    for (int id : env.sim.villagers.order) {
        const Villager* v = env.sim.villagers.get(id);
        if (!v || v->owner != pid) continue;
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

    r.wall_s     = wall;
    r.fitness_val = compute_fitness(r, horizon_s);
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
                          DefinedScores* scored) {
    // The epsilon draw stays first so a recorded score does not consume randomness.
    int explored = -1;
    if (kind != PolicyType::Prior && eps > 0 &&
        std::uniform_real_distribution<>(0, 1)(rng) < eps)
        explored = legal[std::uniform_int_distribution<size_t>(0, legal.size()-1)(rng)];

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
        return choose_scored_action(legal, scores, prior, 1e-12);
    }

    if (kind == PolicyType::QTrees) {
        if (scored && params.trees) {
            tree_action_scores(*params.trees, phi, legal, scored->values);
            scored->kind = ActionScoreKind::QValue;
        }
        if (explored >= 0) return explored;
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
            const std::string& checkpoint = {}, bool with_scores = false,
            double horizon_s = -1.0) {
    const double ep_h = (horizon_s > 0.0) ? horizon_s : H;
    auto t0 = std::chrono::steady_clock::now();
    // default_civ() is thread_local (model.hpp:344), so no mutex needed for parallel construction.
    // gen_map_size is set once in run_rl_train before any threads start.
    default_civ() = task.civ;
    std::string named = task.map == "gen" ? "" : task.map;
    auto env = std::make_unique<MacroEnv>(task.seed, ep_h, 0.5, false, k_mech, named, rl_players);
    env->enable_wonder(ep_h);
    env->set_seat(rl_player_side);
    if (rl_players >= 2 && rl_opp_vec_set) {
        int opp_pid = (env->pol.player == 1) ? 2 : 1;
        env->opponent = Policy::boom_rule();
        env->opponent.player = opp_pid;
        apply_search_vector(env->opponent, rl_opp_vec.data());
        env->opponent.go_wonder = true;
        env->opponent_uses_prior = false;
    }

    std::mt19937_64 rng64(seed);
    std::mt19937    rng(static_cast<uint32_t>(rng64()));

    std::vector<Step> traj;
    std::vector<int> act_counts(A, 0);
    while (!ep_done(*env)) {
        auto phi   = observation(*env);
        const double time = env->sim.time;
        const int tick = env->sim.tick;
        const int player = env->pol.player;
        const int map_seed = env->sim.seed;
        auto legal = env->legal_indices();
        int  prior = env->prior_index();
        DefinedScores scored;
        int  act   = choose_action(kind, params, phi, legal, prior, rng, eps,
                                   (record && with_scores) ? &scored : nullptr);
        if (act >= 0 && act < A) act_counts[act]++;
        double r   = 0;
        try { r = env->step(act); } catch (...) { env->done = true; }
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
    EpResult res = extract_result(*env, wall, ep_h);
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
          int seed_base, const std::string& checkpoint = {}, bool with_scores = false,
          double horizon_s = -1.0) {
    std::vector<RoundResult> results(nb);
    std::vector<std::thread> threads(nb);
    for (int i = 0; i < nb; i++) {
        const Task& task = train[(done + i) % train.size()];
        uint64_t seed = static_cast<uint64_t>(seed_base + done + i);
        threads[i] = std::thread([&, i, task, seed, checkpoint, with_scores, horizon_s]() {
            auto [traj, res] = run_episode(task, kind, params, eps, seed, record, reward_mode,
                                           checkpoint, with_scores, horizon_s);
            results[i].traj = std::move(traj);
            results[i].res  = res;
        });
    }
    for (auto& t : threads) t.join();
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

static JV evaluate(const std::vector<Task>& test, PolicyType kind, const Params& eval_params,
                   int workers, const std::string& checkpoint, int episode_num = 0) {
    Params ep = eval_params;
    ep.greedy = true;
    int n = static_cast<int>(test.size());
    std::vector<RoundResult> all_res;
    for (int done = 0; done < n; ) {
        int nb = std::min(workers, n - done);
        auto batch = run_round(test, done, nb, kind, ep, 0.0, trace_inputs, "cpp", 1000,
                               checkpoint, trace_inputs, eval_H);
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
        g["map"]             = test[i].map;
        g["seed"]            = test[i].seed;
        g["civ"]             = test[i].civ;
        g["fitness"]         = r.fitness_val;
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
        if (trace_inputs) {
            JV decisions = JV::array();
            JV final_outcome;
            final_outcome["wonder"] = (r.wonder >= 0) ? JV(r.wonder) : JV(nullptr);
            final_outcome["fitness"] = r.fitness_val;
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
    ev["fitness"]       = sum_fit / n;
    ev["wonder_rate"]   = static_cast<double>(n_wonder) / n;
    ev["wonder_time"]   = n_wt > 0 ? JV(sum_wt / n_wt) : JV(nullptr);
    ev["castle_rate"]   = static_cast<double>(n_castle) / n;
    ev["imperial_rate"] = static_cast<double>(n_imperial) / n;
    ev["checkpoint"]    = checkpoint;
    ev["checkpoint_params"] = serialize_checkpoint(kind, eval_params);
    ev["games"]         = games;
    return ev;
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
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; cp["mean_fitness"] = mean_fit;
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "q_tab ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.Q = Q;
            JV ev = evaluate(test, PolicyType::QTab, ep, workers, "q_tab@" + std::to_string(done), done);
            ev["episodes"]     = done;
            ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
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

// --------------------------------------------------------------------- linear Q-family
static JV run_lin(const std::string& algo, const std::vector<Task>& train,
                  const std::vector<Task>& test, int episodes, int workers,
                  double lr, double eps, const std::string& reward_mode) {
    std::vector<double> W(A * feature_count, 0.0);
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
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; cp["mean_fitness"] = mean_fit;
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << algo << " ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.W = W;
            JV ev = evaluate(test, PolicyType::QLin, ep, workers, algo + "@" + std::to_string(done), done);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = algo; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve;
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

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "fqi_trees"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    JV evs = JV::array(); evs.push_back(ev);
    out["evals"] = evs; out["train_curve"] = JV::array();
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
                         const std::string& reward_mode, const std::string& potential_path) {
    std::vector<double> W(A * feature_count, 0.0);
    std::vector<double> w(feature_count, 0.0);
    double beta = 2.0;
    double lr   = lr_in > 0 ? lr_in : 0.03;
    double gamma = gae_gamma > 0 ? gae_gamma : 0.99;

    if (algo == "ac_dirichlet") {
        beta = 0.0;
        std::mt19937 rng0(42);
        std::gamma_distribution<double> gam(1.0, 1.0);
        std::vector<double> g(A);
        double gsum = 0;
        for (int a = 0; a < A; a++) { g[a] = gam(rng0); gsum += g[a]; }
        for (int a = 0; a < A; a++) W[a*feature_count+0] = std::log(g[a] / gsum);
    }

    PotentialModel pot_model;
    bool use_potential = (algo == "ac_shaped");
    if (use_potential && !pot_model.load(potential_path)) {
        std::cerr << "WARNING: potential file not found at " << potential_path << "\n";
        use_potential = false;
    }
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
                    for (int i = 0; i < feature_count; i++) gw[i] += (G_ret[t] - V[t]) * phi[i];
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
        JV cp; cp["episodes"] = done; cp["mean_return"] = mean_ret; cp["mean_fitness"] = mean_fit;
        curve.push_back(cp);

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << algo << " ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " beta " << beta << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.W = W; ep.w = w; ep.beta = beta; ep.greedy = true;
            JV ev = evaluate(test, PolicyType::Softmax, ep, workers, algo + "@" + std::to_string(done), done);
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
    return out;
}

// --------------------------------------------------------------------- Linear Q-Learning with Experience Replay (Ch. 17.7)
static JV run_replay_q(const std::vector<Task>& train, const std::vector<Task>& test,
                       int episodes, int workers, double lr, double eps, const std::string& reward_mode) {
    struct Trans {
        std::vector<double> phi, phi2;
        std::vector<int> leg2;
        int act = 0;
        double r = 0.0;
        bool terminal = false;
    };
    std::vector<double> W(A * feature_count, 0.0);
    double alpha = lr > 0 ? lr : 0.02;
    constexpr double gamma = 0.99;
    constexpr size_t kBufCap = 4096;
    constexpr int kBatch = 64;
    constexpr int kGradSteps = 8;
    std::vector<Trans> buf;
    buf.reserve(kBufCap);
    size_t write_pos = 0;
    std::mt19937 rng(4217);

    int done = 0;
    auto t0 = std::chrono::steady_clock::now();
    JV log = JV::array(), curve = JV::array();
    std::set<int> ckpts = {std::max(1, episodes / 2), episodes};

    while (done < episodes) {
        int nb = std::min(workers, episodes - done);
        Params p; p.W = W;
        auto rounds = run_round(train, done, nb, PolicyType::QLin, p, eps, true, reward_mode, 7);

        for (auto& rr : rounds) {
            const auto& traj = rr.traj;
            for (size_t t = 0; t < traj.size(); t++) {
                Trans tr;
                tr.phi = traj[t].phi;
                tr.act = traj[t].action;
                tr.r   = traj[t].reward;
                if (t + 1 < traj.size()) {
                    tr.phi2 = traj[t + 1].phi;
                    tr.leg2 = traj[t + 1].legal;
                    tr.terminal = false;
                } else {
                    tr.terminal = true;
                }
                if (buf.size() < kBufCap) {
                    buf.push_back(std::move(tr));
                } else {
                    buf[write_pos] = std::move(tr);
                    write_pos = (write_pos + 1) % kBufCap;
                }
            }
            if (buf.size() >= 16) {
                std::uniform_int_distribution<size_t> dist(0, buf.size() - 1);
                for (int gs = 0; gs < kGradSteps; gs++) {
                    std::vector<double> gW(A * feature_count, 0.0);
                    int bsz = std::min<int>(kBatch, static_cast<int>(buf.size()));
                    for (int bi = 0; bi < bsz; bi++) {
                        const Trans& tr = buf[dist(rng)];
                        double q = 0.0;
                        for (int i = 0; i < feature_count; i++) q += W[tr.act * feature_count + i] * tr.phi[i];
                        double nxt = 0.0;
                        if (!tr.terminal && !tr.leg2.empty()) {
                            bool first = true;
                            for (int b : tr.leg2) {
                                double qb = 0.0;
                                for (int i = 0; i < feature_count; i++) qb += W[b * feature_count + i] * tr.phi2[i];
                                if (first || qb > nxt) { nxt = qb; first = false; }
                            }
                        }
                        double td = std::max(-5.0, std::min(5.0, tr.r + gamma * nxt - q));
                        for (int i = 0; i < feature_count; i++) gW[tr.act * feature_count + i] += td * tr.phi[i];
                    }
                    double gnorm2 = 0.0;
                    for (double v : gW) gnorm2 += v * v;
                    double scale = alpha / std::max(1.0, static_cast<double>(bsz));
                    double gn = std::sqrt(gnorm2);
                    if (gn > 10.0) scale *= (10.0 / gn);
                    for (int i = 0; i < A * feature_count; i++) W[i] += scale * gW[i];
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
        std::cout << "replay_q ep " << done << " ret " << mean_ret << " fit " << mean_fit
                  << " buf " << buf.size() << " (" << static_cast<int>(wall) << "s)\n" << std::flush;

        if (ckpts.count(done)) {
            Params ep; ep.W = W;
            JV ev = evaluate(test, PolicyType::QLin, ep, workers, "replay_q@" + std::to_string(done), done);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = "replay_q"; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve; out["replay_buffer_size"] = static_cast<int>(buf.size());
    return out;
}

// --------------------------------------------------------------------- Chapter 12 Policy Gradients: natural_pg, trpo, ppo
static JV run_pg_family(const std::string& algo, const std::vector<Task>& train,
                        const std::vector<Task>& test, int episodes, int workers,
                        double lr_in, double gae_gamma, double gae_lambda,
                        const std::string& reward_mode) {
    const int P = A * feature_count + 1;
    std::vector<double> W(A * feature_count, 0.0);
    std::vector<double> w(feature_count, 0.0);
    double beta = 2.0;
    double gamma = gae_gamma > 0 ? gae_gamma : 0.99;
    double lam   = gae_lambda >= 0 ? gae_lambda : 0.95;
    double lr    = lr_in > 0 ? lr_in : (algo == "natural_pg" ? 0.05 : 0.03);
    constexpr double kDamping = 1e-2;
    constexpr int kCgIters = 20;
    constexpr double kTrpoEps = 0.01;
    constexpr double kPpoClip = 0.2;
    constexpr int kPpoEpochs = 4;

    struct FlatStep {
        std::vector<double> phi;
        std::vector<int> legal;
        int prior = 0;
        int act = 0;
        double adv = 0.0;
        double old_prob = 1.0;
        std::vector<double> old_legal_probs;
    };

    auto eval_step_probs = [&](const std::vector<double>& th, const FlatStep& fs, std::vector<double>& probs) {
        probs.resize(fs.legal.size());
        double mx = -1e300;
        for (size_t j = 0; j < fs.legal.size(); j++) {
            int a = fs.legal[j];
            double z = (a == fs.prior ? th.back() : 0.0);
            for (int f = 0; f < feature_count; f++) z += th[a * feature_count + f] * fs.phi[f];
            probs[j] = z;
            mx = std::max(mx, z);
        }
        double s = 0.0;
        for (double& z : probs) { z = std::exp(z - mx); s += z; }
        for (double& z : probs) z /= std::max(s, 1e-30);
    };

    auto fisher_vp = [&](const std::vector<FlatStep>& batch, const std::vector<double>& th,
                         const std::vector<double>& v, double damping) {
        std::vector<double> out(P, 0.0);
        std::vector<double> probs;
        for (const auto& fs : batch) {
            eval_step_probs(th, fs, probs);
            double sv = 0.0;
            for (size_t j = 0; j < fs.legal.size(); j++) {
                int a = fs.legal[j];
                double d = log_policy_gradient(a == fs.act, probs[j]);
                for (int f = 0; f < feature_count; f++) sv += (d * fs.phi[f]) * v[a * feature_count + f];
                if (a == fs.prior) sv += d * v.back();
            }
            for (size_t j = 0; j < fs.legal.size(); j++) {
                int a = fs.legal[j];
                double d = log_policy_gradient(a == fs.act, probs[j]) * sv;
                for (int f = 0; f < feature_count; f++) out[a * feature_count + f] += d * fs.phi[f];
                if (a == fs.prior) out.back() += d;
            }
        }
        double invT = 1.0 / std::max<size_t>(1, batch.size());
        for (int i = 0; i < P; i++) out[i] = out[i] * invT + damping * v[i];
        return out;
    };

    auto dot_vec = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
        return s;
    };

    auto cg_solve = [&](const std::vector<FlatStep>& batch, const std::vector<double>& th, const std::vector<double>& b) {
        std::vector<double> x(P, 0.0), r = b, p = b;
        double rs = dot_vec(r, r);
        if (rs < 1e-12) return x;
        for (int it = 0; it < kCgIters; it++) {
            auto Ap = fisher_vp(batch, th, p, kDamping);
            double denom = dot_vec(p, Ap);
            if (denom <= 1e-12 || !std::isfinite(denom)) break;
            double a_step = rs / denom;
            for (int i = 0; i < P; i++) { x[i] += a_step * p[i]; r[i] -= a_step * Ap[i]; }
            double rs_new = dot_vec(r, r);
            if (!std::isfinite(rs_new) || rs_new < 1e-12) break;
            double b_step = rs_new / rs;
            for (int i = 0; i < P; i++) p[i] = r[i] + b_step * p[i];
            rs = rs_new;
        }
        return x;
    };

    int done = 0;
    auto t0 = std::chrono::steady_clock::now();
    JV log = JV::array(), curve = JV::array();
    std::set<int> ckpts = {std::max(1, episodes / 2), episodes};

    while (done < episodes) {
        int nb = std::min(workers, episodes - done);
        Params p; p.W = W; p.beta = beta;
        auto rounds = run_round(train, done, nb, PolicyType::Softmax, p, 0.0, true, reward_mode, 7);

        std::vector<double> theta(P);
        for (int i = 0; i < P - 1; i++) theta[i] = W[i];
        theta.back() = beta;

        std::vector<FlatStep> batch;
        std::vector<double> gw(feature_count, 0.0);
        int total_T = 0;
        for (auto& rr : rounds) {
            const auto& traj = rr.traj;
            int T = static_cast<int>(traj.size());
            if (T == 0) continue;
            total_T += T;
            std::vector<double> V(T), delta(T), adv(T), Gret(T);
            for (int t = 0; t < T; t++) {
                double v = 0.0;
                for (int i = 0; i < feature_count; i++) v += w[i] * traj[t].phi[i];
                V[t] = v;
            }
            for (int t = 0; t < T; t++) {
                double vn = (t + 1 < T) ? V[t + 1] : 0.0;
                delta[t] = traj[t].reward + gamma * vn - V[t];
            }
            double run_a = 0.0, run_g = 0.0;
            for (int t = T - 1; t >= 0; t--) {
                run_a = delta[t] + gamma * lam * run_a;
                adv[t] = run_a;
                run_g = traj[t].reward + gamma * run_g;
                Gret[t] = run_g;
            }
            for (int t = 0; t < T; t++) {
                for (int i = 0; i < feature_count; i++) gw[i] += (Gret[t] - V[t]) * traj[t].phi[i];
                FlatStep fs;
                fs.phi = traj[t].phi;
                fs.legal = traj[t].legal;
                fs.prior = traj[t].prior_action;
                fs.act = traj[t].action;
                fs.adv = adv[t];
                eval_step_probs(theta, fs, fs.old_legal_probs);
                fs.old_prob = 1e-12;
                for (size_t j = 0; j < fs.legal.size(); j++)
                    if (fs.legal[j] == fs.act) fs.old_prob = std::max(fs.old_legal_probs[j], 1e-12);
                batch.push_back(std::move(fs));
            }
        }

        if (!batch.empty()) {
            // Update linear critic (MSE descent)
            double invT = 1.0 / std::max(1, total_T);
            for (int i = 0; i < feature_count; i++) w[i] += 0.05 * std::max(-2.0, std::min(2.0, gw[i] * invT));

            // Normalize advantages across batch for stable PG/TRPO/PPO steps
            double amean = 0.0, avar = 0.0;
            for (const auto& fs : batch) amean += fs.adv;
            amean /= static_cast<double>(batch.size());
            for (const auto& fs : batch) avar += (fs.adv - amean) * (fs.adv - amean);
            double astd = std::sqrt(avar / std::max<size_t>(1, batch.size())) + 1e-8;
            for (auto& fs : batch) fs.adv = (fs.adv - amean) / astd;

            // Compute policy gradient g
            std::vector<double> g(P, 0.0);
            for (const auto& fs : batch) {
                for (size_t j = 0; j < fs.legal.size(); j++) {
                    int a = fs.legal[j];
                    double d = log_policy_gradient(a == fs.act, fs.old_legal_probs[j]) * fs.adv;
                    for (int f = 0; f < feature_count; f++) g[a * feature_count + f] += d * fs.phi[f];
                    if (a == fs.prior) g.back() += d;
                }
            }
            for (double& x : g) x /= static_cast<double>(batch.size());

            if (algo == "natural_pg") {
                auto dir = cg_solve(batch, theta, g);
                double dn = std::sqrt(dot_vec(dir, dir));
                double cap = (dn > 5.0) ? (5.0 / dn) : 1.0;
                for (int i = 0; i < P; i++) theta[i] += lr * cap * dir[i];
            } else if (algo == "trpo") {
                auto dir = cg_solve(batch, theta, g);
                auto fdir = fisher_vp(batch, theta, dir, 0.0);
                double quad = dot_vec(dir, fdir);
                if (quad > 1e-12 && std::isfinite(quad)) {
                    double scale = std::sqrt(2.0 * kTrpoEps / quad);
                    double surr_old = 0.0;
                    for (const auto& fs : batch) surr_old += fs.adv;
                    surr_old /= static_cast<double>(batch.size());
                    double frac = 1.0;
                    std::vector<double> probs;
                    for (int bt = 0; bt <= 10; bt++) {
                        std::vector<double> cand(P);
                        for (int i = 0; i < P; i++) cand[i] = theta[i] + frac * scale * dir[i];
                        double surr = 0.0, kl = 0.0;
                        for (const auto& fs : batch) {
                            eval_step_probs(cand, fs, probs);
                            double taken = 1e-12;
                            for (size_t j = 0; j < fs.legal.size(); j++) {
                                if (fs.legal[j] == fs.act) taken = probs[j];
                                double po = std::max(fs.old_legal_probs[j], 1e-12);
                                double pn = std::max(probs[j], 1e-12);
                                kl += po * std::log(po / pn);
                            }
                            surr += (taken / fs.old_prob) * fs.adv;
                        }
                        surr /= static_cast<double>(batch.size());
                        kl   /= static_cast<double>(batch.size());
                        if (std::isfinite(kl) && kl <= kTrpoEps + 1e-8 && surr >= surr_old - 1e-8) {
                            theta = std::move(cand);
                            break;
                        }
                        frac *= 0.5;
                    }
                }
            } else if (algo == "ppo") {
                std::vector<double> m(P, 0.0), v(P, 0.0), probs;
                for (int ep_i = 1; ep_i <= kPpoEpochs; ep_i++) {
                    std::vector<double> grad(P, 0.0);
                    for (const auto& fs : batch) {
                        eval_step_probs(theta, fs, probs);
                        double taken = 1e-12;
                        for (size_t j = 0; j < fs.legal.size(); j++)
                            if (fs.legal[j] == fs.act) taken = probs[j];
                        double ratio = taken / fs.old_prob;
                        bool clipped = (fs.adv > 0.0 && ratio > 1.0 + kPpoClip) || (fs.adv < 0.0 && ratio < 1.0 - kPpoClip);
                        if (clipped) continue;
                        double weight = ratio * fs.adv;
                        for (size_t j = 0; j < fs.legal.size(); j++) {
                            int a = fs.legal[j];
                            double d = log_policy_gradient(a == fs.act, probs[j]) * weight;
                            for (int f = 0; f < feature_count; f++) grad[a * feature_count + f] += d * fs.phi[f];
                            if (a == fs.prior) grad.back() += d;
                        }
                    }
                    double invB = 1.0 / static_cast<double>(batch.size());
                    for (int i = 0; i < P; i++) {
                        double gi = grad[i] * invB;
                        m[i] = 0.9 * m[i] + 0.1 * gi;
                        v[i] = 0.999 * v[i] + 0.001 * gi * gi;
                        double mh = m[i] / (1.0 - std::pow(0.9, ep_i));
                        double vh = v[i] / (1.0 - std::pow(0.999, ep_i));
                        theta[i] += lr * mh / (std::sqrt(vh) + 1e-8);
                    }
                }
            }
            for (int i = 0; i < P - 1; i++) W[i] = theta[i];
            beta = theta.back();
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
            Params ep; ep.W = W; ep.w = w; ep.beta = beta; ep.greedy = true;
            JV ev = evaluate(test, PolicyType::Softmax, ep, workers, algo + "@" + std::to_string(done), done);
            ev["episodes"] = done; ev["train_wall_s"] = wall;
            log.push_back(ev);
            std::cout << "  eval: fit " << ev["fitness"].d_ << "\n" << std::flush;
        }
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    JV out; out["algo"] = algo; out["episodes"] = episodes; out["wall_s"] = total_wall;
    out["evals"] = log; out["train_curve"] = curve; out["beta_end"] = beta;
    double wnorm = 0; for (double v : W) wnorm += v * v;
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
    H = 3600.0;
    eval_H = -1.0;
    std::string algo        = "";
    std::string observations = "v1";
    std::string out_path    = "";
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

    std::string opponent_vector = "";
    rl_players = 1;
    rl_player_side = 1;
    rl_opp_vec_set = false;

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
        else if (a == "--lr")            lr          = std::stod(next());
        else if (a == "--eps")           eps         = std::stod(next());
        else if (a == "--gamma")         gae_gamma   = std::stod(next());
        else if (a == "--gae-lambda")    gae_lam     = std::stod(next());
        else if (a == "--horizon")       H           = std::stod(next());
        else if (a == "--eval-horizon")  eval_H      = std::stod(next());
        else if (a == "--players")       rl_players  = std::stoi(next());
        else if (a == "--player-side")   rl_player_side = std::stoi(next());
        else if (a == "--opponent-vector") opponent_vector = next();
    }
    if (eval_H <= 0.0) eval_H = H;
    if (!opponent_vector.empty()) {
        if (!load_vec_file(opponent_vector, rl_opp_vec)) {
            std::cerr << "Cannot read --opponent-vector " << opponent_vector << "\n";
            return 1;
        }
        rl_opp_vec_set = true;
    }

    if (algo.empty()) {
        std::cerr << "usage: aoe2sim rl_train --algo ALGO [options]\n"
                  << "  ALGO: prior|random_legal|q_tab|sarsa_lin|q_lin|mc_lin|replay_q|fqi_trees|lspi|ac|ac_gae|ac_shaped|ac_dirichlet|reinforce|natural_pg|trpo|ppo\n"
                  << "  --episodes N    (default 128)\n"
                  << "  --workers N     (default 8)\n"
                  << "  --reward-mode   cpp|fitness|combined (default combined)\n"
                  << "  --tasks FILE    task JSON\n"
                  << "  --observations v1|v2|v2_priority|v3|v3_priority (default v1)\n"
                  << "  --trace-inputs   record legal actions, the choice, and model scores at each eval decision\n"
                  << "  --horizon S       training episode horizon in game seconds (default 3600)\n"
                  << "  --eval-horizon S  held-out evaluation horizon in game seconds (default same as --horizon)\n"
                  << "  --out FILE      output JSON\n";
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
    } catch (const std::exception& ex) {
        std::cerr << "Task file error: " << ex.what() << "\n";
        return 1;
    }

    MacroEnv::gen_map_size = 120;  // set once; default_civ() is thread_local so no mutex needed

    std::cout << "rl_train algo=" << algo << " episodes=" << episodes
              << " workers=" << workers << " reward=" << reward_mode
              << " obs=" << observations
              << " train=" << train_tasks.size() << " test=" << test_tasks.size() << "\n"
              << std::flush;

    JV result;
    static const std::set<std::string> lin_algos = {"sarsa_lin", "q_lin", "mc_lin"};
    static const std::set<std::string> ac_algos  = {"ac", "ac_gae", "ac_shaped", "ac_dirichlet", "reinforce"};
    static const std::set<std::string> pg_algos  = {"natural_pg", "trpo", "ppo"};

    if (algo == "q_tab")
        result = run_q_tab(train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode);
    else if (lin_algos.count(algo))
        result = run_lin(algo, train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode);
    else if (algo == "replay_q")
        result = run_replay_q(train_tasks, test_tasks, episodes, workers, lr, eps, reward_mode);
    else if (algo == "fqi_trees")
        result = run_fqi_trees(train_tasks, test_tasks, episodes, workers, reward_mode);
    else if (algo == "lspi")
        result = run_lspi(train_tasks, test_tasks, episodes, workers, reward_mode);
    else if (ac_algos.count(algo))
        result = run_ac_family(algo, train_tasks, test_tasks, episodes, workers,
                               lr, gae_gamma, gae_lam, reward_mode, potential);
    else if (pg_algos.count(algo))
        result = run_pg_family(algo, train_tasks, test_tasks, episodes, workers,
                               lr, gae_gamma, gae_lam, reward_mode);
    else if (algo == "prior")
        result = run_prior_baseline(test_tasks, workers);
    else if (algo == "random_legal" || algo == "random")
        result = run_random_legal(test_tasks, workers);
    else {
        std::cerr << "Unknown algo: " << algo << "\n";
        return 1;
    }

    const bool is_softmax_algo = ac_algos.count(algo) || pg_algos.count(algo);
    result["observation_version"] = observation_version;
    result["feature_names"] = JV::array();
    for (const char* name : feature_names) result["feature_names"].push_back(JV(name));
    result["feature_scales"] = JV::array();
    for (double scale : feature_scales) result["feature_scales"].push_back(JV(scale));
    result["worker_semantics"] = "owned villagers in WalkResource, Gather, or Return mode targeting the resource kind, or holding resume_resource_id of that kind; active_fishing_ships counts living owned fishing_ship units in fish mode";
    if (algo == "q_tab") result["agg_state_version"] = "v1_672";
    if (is_softmax_algo && algo != "reinforce") result["critic_version"] = observation_version;
    JV behavior;
    behavior["algo"] = algo;
    behavior["reward_mode"] = reward_mode;
    behavior["horizon_s"] = H;
    behavior["eval_horizon_s"] = eval_H;
    behavior["train_epsilon"] = is_softmax_algo ? 0.0 : ((algo == "fqi_trees" || algo == "lspi") ? 0.3 : ((algo == "prior") ? 0.0 : ((algo == "random_legal" || algo == "random") ? 1.0 : eps)));
    behavior["train_temperature"] = is_softmax_algo ? 1.0 : 0.0;
    behavior["eval_epsilon"] = 0.0;
    behavior["eval_temperature"] = 0.0;
    behavior["eval_greedy"] = (algo != "random_legal" && algo != "random");
    behavior["lr"] = lr > 0 ? lr : (algo == "q_tab" ? 0.2 : ((lin_algos.count(algo) || algo == "replay_q") ? 0.02 : (algo == "natural_pg" ? 0.05 : (is_softmax_algo ? 0.03 : 0.0))));
    behavior["gamma"] = gae_gamma;
    behavior["gae_lambda"] = gae_lam;
    behavior["prior_bonus_init"] = (is_softmax_algo && algo != "ac_dirichlet") ? 2.0 : 0.0;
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

// =========================================================================
// UNIVERSAL HEAD-TO-HEAD 1v1 DUEL & SOLO REPLAY RUNNER (ALL 24 ALGORITHMS)
// =========================================================================
namespace {

struct DuelAgent {
    std::string type = "prior";   // vec | rl | mcts | acmcts | prior
    std::string path;             // .vec or RL checkpoint JSON
    std::string micro_path;       // optional micro/base .vec for mcts / acmcts
    std::string variant = "standard";
    int sims = 6;
    int depth = 3;
    double lookahead = 60.0;
    double interval = 60.0;
    int particles = 4;
    double pw_k = 2.0, pw_alpha = 0.5, dpw_k = 1.5, dpw_alpha = 0.5, despot_lambda = 0.005;

    // Loaded state
    std::array<double, NCOORD> vec{};
    bool has_vec = false;
    std::string checkpoint_kind;
    rl::PolicyType rl_kind = rl::PolicyType::Prior;
    rl::Params rl_params;
    std::unique_ptr<rl::ExtraTreesModel> rl_trees;
    std::string obs_ver = "v1";
    std::unique_ptr<Mcts> mcts;
    double next_decision = 0.0;

    void load(int rng_seed) {
        if (type != "prior" && type != "vec" && type != "rl" && type != "mcts" && type != "acmcts")
            throw std::runtime_error("unknown duel controller: " + type);
        if ((type == "rl" || type == "acmcts") && path.empty())
            throw std::runtime_error(type + " requires a checkpoint path");
        if (!micro_path.empty()) {
            if (!rl::load_vec_file(micro_path, vec))
                throw std::runtime_error("cannot read micro vector: " + micro_path);
            has_vec = true;
        }
        if (type == "vec") {
            if (!rl::load_vec_file(path, vec))
                throw std::runtime_error("cannot read vector: " + path);
            has_vec = true;
        } else if (type == "rl" || type == "acmcts") {
            if (!path.empty()) {
                Json doc = load_json_file(path);
                const Json* ck = doc.find("checkpoint_params");
                if (!ck && doc.has("evals") && !doc["evals"].a.empty()) {
                    const Json& last_ev = doc["evals"].a.back();
                    ck = last_ev.find("checkpoint_params");
                }
                if (!ck) ck = &doc;
                std::string k = ck->str("kind");
                if (k == "q_table") k = "q_tab";
                if (k == "linear_q") k = "q_lin";
                checkpoint_kind = k;
                obs_ver = ck->str("observation_version", doc.str("observation_version", "v1"));
                rl_params.greedy = true;
                const size_t features = macro_observation_names(obs_ver).size();
                auto read_weights = [&](const char* key, size_t expected, std::vector<double>& weights) {
                    const Json* values = ck->find(key);
                    if (!values || values->type != Json::Arr || values->a.size() != expected)
                        throw std::runtime_error("invalid " + k + " checkpoint shape for " + key + ": " + path);
                    weights.reserve(expected);
                    for (const auto& value : values->a) {
                        if (value.type != Json::Num || !std::isfinite(value.n))
                            throw std::runtime_error("invalid weight in checkpoint: " + path);
                        weights.push_back(value.n);
                    }
                };
                if (k == "q_tab") {
                    rl_kind = rl::PolicyType::QTab;
                    read_weights("Q", rl::S * rl::A, rl_params.Q);
                } else if (k == "q_lin") {
                    rl_kind = rl::PolicyType::QLin;
                    read_weights("W", rl::A * features, rl_params.W);
                } else if (k == "softmax") {
                    rl_kind = rl::PolicyType::Softmax;
                    rl_params.beta = ck->num("beta", 0.0);
                    read_weights("W", rl::A * features, rl_params.W);
                } else if (k == "extra_trees") {
                    rl_kind = rl::PolicyType::QTrees;
                    rl_trees = std::make_unique<rl::ExtraTreesModel>();
                    rl_trees->n_features = ck->inum("n_features", static_cast<int>(macro_observation_names(obs_ver).size()) + 1);
                    if (const Json* ts = ck->find("trees")) {
                        for (const auto& tj : ts->a) {
                            rl::ExtraTree tr;
                            for (const auto& nj : tj.a) {
                                using NodeT = decltype(tr.nodes)::value_type;
                                NodeT nd;
                                nd.feature   = static_cast<int>(nj[0].n);
                                nd.threshold = static_cast<float>(nj[1].n);
                                nd.leaf_val  = static_cast<float>(nj[2].n);
                                nd.left      = static_cast<int>(nj[3].n);
                                nd.right     = static_cast<int>(nj[4].n);
                                tr.nodes.push_back(nd);
                            }
                            rl_trees->trees.push_back(std::move(tr));
                        }
                    }
                    if (rl_trees->trees.empty() ||
                        std::any_of(rl_trees->trees.begin(), rl_trees->trees.end(),
                                    [](const auto& tree) { return tree.nodes.empty(); }))
                        throw std::runtime_error("empty tree ensemble in checkpoint: " + path);
                    rl_params.trees = rl_trees.get();
                } else if (k == "random_legal") {
                    rl_kind = rl::PolicyType::Random;
                } else if (k == "prior_checklist") {
                    rl_kind = rl::PolicyType::Prior;
                } else {
                    throw std::runtime_error("unsupported checkpoint kind '" + k + "': " + path);
                }
            }
            if (type == "acmcts") {
                mcts = std::make_unique<Mcts>(sims, static_cast<uint32_t>(rng_seed));
                mcts->lookahead = lookahead;
                mcts->max_depth = depth;
                mcts->variant = "standard";
            }
        } else if (type == "mcts") {
            mcts = std::make_unique<Mcts>(sims, static_cast<uint32_t>(rng_seed));
            mcts->lookahead = lookahead;
            mcts->max_depth = depth;
            mcts->variant = variant;
            mcts->pw_k = pw_k;
            mcts->pw_alpha = pw_alpha;
            mcts->dpw_k = dpw_k;
            mcts->dpw_alpha = dpw_alpha;
            mcts->n_particles = particles;
            mcts->despot_lambda = despot_lambda;
        }
    }

    JV controller_summary() const {
        JV result;
        result["type"] = type;
        if (!checkpoint_kind.empty()) {
            result["checkpoint_kind"] = checkpoint_kind;
            result["observation_version"] = obs_ver;
        }
        if (mcts) result["variant"] = mcts->variant;
        return result;
    }

    Policy make_policy(int pid) const {
        Policy pol = (type == "vec") ? Policy::boom_rule() : Policy::prior_rule();
        pol.player = pid;
        if (has_vec) {
            if (type == "vec") {
                apply_search_vector(pol, vec.data());
            } else {
                // Apply micro/villager settings from vector while keeping macro-option controllability
                Policy tmp = pol;
                apply_search_vector(tmp, vec.data());
                pol.farm_when_no_food = tmp.farm_when_no_food;
                pol.feudal_villager_count = tmp.feudal_villager_count;
                pol.castle_villager_count = tmp.castle_villager_count;
                pol.imperial_villager_count = tmp.imperial_villager_count;
                pol.wonder_builders = tmp.wonder_builders;
                pol.landing_explore_s = tmp.landing_explore_s;
                pol.boar_retreat_distance = tmp.boar_retreat_distance;
                pol.boar_lure_at = tmp.boar_lure_at;
                pol.sheep_at_tc_count = tmp.sheep_at_tc_count;
                pol.per_boar = tmp.per_boar;
                pol.builder_busy_weight = tmp.builder_busy_weight;
                pol.builder_carry_weight = tmp.builder_carry_weight;
                pol.max_villagers_per_node = tmp.max_villagers_per_node;
                pol.idle_rule = tmp.idle_rule;
            }
        }
        pol.go_wonder = true;
        return pol;
    }

    int choose(MacroEnv& env, std::mt19937& rng) {
        if (type == "vec") return 0;
        if (type == "prior") return env.prior_index();
        if (type == "rl") {
            auto phi = macro_observation(env, obs_ver);
            auto legal = env.legal_indices();
            int prior = env.prior_index();
            rl::select_observation_schema(obs_ver);
            return rl::choose_action(rl_kind, rl_params, phi, legal, prior, rng, 0.0, nullptr);
        }
        if (type == "mcts" && mcts) {
            return mcts->choose(env);
        }
        if (type == "acmcts" && mcts) {
            auto prev_fn = env.prior_fn;
            env.prior_fn = std::make_shared<std::function<int(MacroEnv&)>>([this, &rng](MacroEnv& e) {
                auto phi = macro_observation(e, obs_ver);
                auto legal = e.legal_indices();
                std::string pname = e.pol.prior_action(e.sim);
                const auto& mnames = macro_action_names();
                int prior = 0;
                for (int i = 0; i < static_cast<int>(mnames.size()); ++i)
                    if (mnames[i] == pname) { prior = i; break; }
                rl::select_observation_schema(obs_ver);
                return rl::choose_action(rl_kind, rl_params, phi, legal, prior, rng, 0.0, nullptr);
            });
            int act = mcts->choose(env);
            env.prior_fn = prev_fn;
            return act;
        }
        return env.prior_index();
    }

    double decision_interval() const {
        if (type == "mcts" || type == "acmcts") return interval;
        return 20.0;
    }
};

static JV player_summary_json(const Simulation& sim, int pid, double horizon) {
    const Player& p = sim.players[pid];
    int vills = 0;
    double sum_walk = 0.0, sum_idle = 0.0;
    for (int id : sim.villagers.order) {
        const Villager* v = sim.villagers.get(id);
        if (v && v->owner == pid) {
            vills++;
            sum_walk += v->time_walk_resource_s + v->time_walk_build_s;
            sum_idle += v->idle_seconds;
        }
    }
    double wprog = 0.0;
    int farms = 0, tcs = 0;
    for (int id : sim.world.buildings.order) {
        const Building* b = sim.world.buildings.get(id);
        if (!b || b->owner != pid) continue;
        if (b->kind == "wonder") wprog = std::max(wprog, b->progress);
        if (b->kind == "farm") farms++;
        if (b->kind == "town_center" && b->complete()) tcs++;
    }
    double fit = (p.wonder_done_at >= 0)
        ? (1.0 + std::max(0.0, (horizon - p.wonder_done_at) / horizon))
        : (0.999 * (rl::age_to_int(p.age) + 0.25 + 0.5 * wprog) / 4.0);
    JV gath = JV::array();
    JV stk = JV::array();
    for (int r = 0; r < 4; ++r) { gath.push_back(JV(p.gathered[r])); stk.push_back(JV(p.stock[r])); }
    JV techs = JV::array();
    for (const auto& tn : p.techs) techs.push_back(JV(tn));
    JV blds;
    blds["farm"] = farms;
    blds["town_center"] = tcs;
    JV j;
    j["player"] = pid;
    j["civ"] = p.civ;
    j["age"] = p.age;
    j["feudal"] = (p.age_completed_at[0] >= 0) ? JV(p.age_completed_at[0]) : JV(nullptr);
    j["castle"] = (p.age_completed_at[1] >= 0) ? JV(p.age_completed_at[1]) : JV(nullptr);
    j["imperial"] = (p.age_completed_at[2] >= 0) ? JV(p.age_completed_at[2]) : JV(nullptr);
    j["wonder"] = (p.wonder_done_at >= 0) ? JV(p.wonder_done_at) : JV(nullptr);
    j["wonder_progress"] = wprog;
    j["villagers"] = vills;
    j["gathered"] = std::move(gath);
    j["stock"] = std::move(stk);
    j["explored"] = p.fog.explored_fraction();
    j["tc_idle"] = p.tc_idle_seconds;
    j["walked_per_villager"] = (vills > 0) ? (sum_walk / vills) : 0.0;
    j["idle_per_villager"] = (vills > 0) ? (sum_idle / vills) : 0.0;
    j["techs"] = std::move(techs);
    j["buildings"] = std::move(blds);
    j["fitness"] = fit;
    return j;
}

class MatchDiagnostics {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    Clock::time_point next = start;
    double interval;

public:
    explicit MatchDiagnostics(double seconds) : interval(seconds) {}

    void report(const Simulation& sim, int players, const char* phase, int planner = 0) {
        if (interval <= 0) return;
        const auto now = Clock::now();
        if (now < next) return;
        next = now + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(interval));
        JV item;
        item["wall_s"] = std::chrono::duration<double>(now - start).count();
        item["game_s"] = sim.time;
        item["phase"] = phase;
        if (planner) item["planning_player"] = planner;
#if defined(__linux__) || defined(__APPLE__)
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
            item["peak_rss_kib"] = static_cast<double>(usage.ru_maxrss) / 1024.0;
#else
            item["peak_rss_kib"] = static_cast<double>(usage.ru_maxrss);
#endif
            item["cpu_s"] = usage.ru_utime.tv_sec + usage.ru_stime.tv_sec
                         + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
        }
#endif
        JV stocks = JV::array();
        for (int pid = 1; pid <= players; ++pid) {
            JV row = JV::array();
            for (double amount : sim.players[pid].stock) row.push_back(amount);
            stocks.push_back(std::move(row));
        }
        item["player_stock_food_wood_gold_stone"] = std::move(stocks);
        std::map<std::string, double> amounts;
        for (const auto& entry : sim.world.resources.data)
            if (entry.second.amount > 0) amounts[entry.second.kind] += entry.second.amount;
        JV remaining;
        for (const auto& entry : amounts) remaining[entry.first] = entry.second;
        item["remaining_map_resources_by_kind"] = std::move(remaining);
        std::cerr << "match_progress " << item.dump(-1) << '\n';
    }
};

}  // namespace

int run_duel(int argc, char** argv) {
    std::string map_name = "arabia#0";
    std::string civ = "generic";
    std::string out_path = "";
    int seed = 0, players = 2, rng_seed = 7000;
    double seconds = 7200.0, diagnostic_interval = 0.0;
    DuelAgent a1, a2;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--map")           map_name = next();
        else if (a == "--seed")          seed = std::stoi(next());
        else if (a == "--civ")           civ = next();
        else if (a == "--players")       players = std::stoi(next());
        else if (a == "--seconds")       seconds = std::stod(next());
        else if (a == "--rng")           rng_seed = std::stoi(next());
        else if (a == "--out")           out_path = next();
        else if (a == "--diagnostic-interval") diagnostic_interval = std::stod(next());
        else if (a == "--p1-type")       a1.type = next();
        else if (a == "--p1-path")       a1.path = next();
        else if (a == "--p1-micro")      a1.micro_path = next();
        else if (a == "--p1-variant")    a1.variant = next();
        else if (a == "--p1-sims")       a1.sims = std::stoi(next());
        else if (a == "--p1-depth")      a1.depth = std::stoi(next());
        else if (a == "--p1-lookahead")  a1.lookahead = std::stod(next());
        else if (a == "--p1-interval")   a1.interval = std::stod(next());
        else if (a == "--p1-particles")  a1.particles = std::stoi(next());
        else if (a == "--p2-type")       a2.type = next();
        else if (a == "--p2-path")       a2.path = next();
        else if (a == "--p2-micro")      a2.micro_path = next();
        else if (a == "--p2-variant")    a2.variant = next();
        else if (a == "--p2-sims")       a2.sims = std::stoi(next());
        else if (a == "--p2-depth")      a2.depth = std::stoi(next());
        else if (a == "--p2-lookahead")  a2.lookahead = std::stod(next());
        else if (a == "--p2-interval")   a2.interval = std::stod(next());
        else if (a == "--p2-particles")  a2.particles = std::stoi(next());
    }

    auto t0 = std::chrono::steady_clock::now();
    try {
        rl::A = static_cast<int>(macro_action_names().size());
        MacroEnv::gen_map_size = 120;
        default_civ() = civ;
        a1.load(rng_seed + 11);
        if (players >= 2) a2.load(rng_seed + 29);

        std::string named = (map_name == "gen") ? "" : map_name;
        MacroEnv env(seed, seconds, 0.5, false, rl::k_mech, named, players);
        env.enable_wonder(seconds);
        env.pol = a1.make_policy(1);
        if (players >= 2) {
            env.opponent = a2.make_policy(2);
            env.opponent_uses_prior = (a2.type != "vec");
        }

        std::mt19937 rng1(static_cast<uint32_t>(rng_seed + 101));
        std::mt19937 rng2(static_cast<uint32_t>(rng_seed + 202));
        const auto& names = macro_action_names();
        a1.next_decision = 0.0;
        a2.next_decision = 0.0;

        MatchDiagnostics diagnostics(diagnostic_interval);
        while (env.sim.time + 1e-9 < seconds && env.sim.winner < 0) {
            // Compute both players' macro choices from the exact same pre-action state
            bool due1 = (a1.type != "vec" && env.sim.time + 1e-9 >= a1.next_decision);
            bool due2 = (players >= 2 && a2.type != "vec" && env.sim.time + 1e-9 >= a2.next_decision);
            diagnostics.report(env.sim, players, due1 || due2 ? "select_action" : "tick",
                               due1 ? 1 : (due2 ? 2 : 0));
            int act1 = -1, act2 = -1;
            if (due1) {
                env.interval = a1.decision_interval();
                act1 = a1.choose(env, rng1);
                a1.next_decision = env.sim.time + a1.decision_interval();
            }
            if (due2) {
                env.interval = a2.decision_interval();
                bool prev_opp_prior = env.opponent_uses_prior;
                env.opponent_uses_prior = (a1.type != "vec");
                std::swap(env.pol, env.opponent);
                act2 = a2.choose(env, rng2);
                std::swap(env.pol, env.opponent);
                env.opponent_uses_prior = prev_opp_prior;
                a2.next_decision = env.sim.time + a2.decision_interval();
            }
            if (due1) {
                std::string an = (act1 >= 0 && act1 < static_cast<int>(names.size())) ? names[act1] : "noop";
                if (!env.pol.legal(env.sim, an)) an = "noop";
                env.pol.execute(env.sim, an);
            }
            if (due2) {
                std::string an = (act2 >= 0 && act2 < static_cast<int>(names.size())) ? names[act2] : "noop";
                if (!env.opponent.legal(env.sim, an)) an = "noop";
                env.opponent.execute(env.sim, an);
            }
            env.pol.update(env.sim);
            if (players >= 2) env.opponent.update(env.sim);
            env.sim.step();
        }

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int winner = 0;
        if (players >= 2) {
            double w1 = env.sim.players[1].wonder_done_at;
            double w2 = env.sim.players[2].wonder_done_at;
            if (w1 >= 0 && (w2 < 0 || w1 < w2)) winner = 1;
            else if (w2 >= 0 && (w1 < 0 || w2 < w1)) winner = 2;
            else winner = 0;
        } else {
            winner = (env.sim.players[1].wonder_done_at >= 0) ? 1 : 0;
        }

        JV res;
        res["map"] = map_name;
        res["seed"] = seed;
        res["civ"] = civ;
        res["players"] = players;
        res["horizon"] = seconds;
        res["end_time"] = env.sim.time;
        res["wall_s"] = wall;
        res["winner"] = winner;
        res["failed"] = false;
        res["p1"] = player_summary_json(env.sim, 1, seconds);
        res["p1"]["controller"] = a1.controller_summary();
        if (players >= 2) {
            res["p2"] = player_summary_json(env.sim, 2, seconds);
            res["p2"]["controller"] = a2.controller_summary();
        }

        std::string dumped = res.dump(2) + "\n";
        if (!out_path.empty()) {
            std::ofstream f(out_path);
            if (!f) { std::cerr << "Cannot write " << out_path << "\n"; return 1; }
            f << dumped;
        } else {
            std::cout << dumped;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "duel failed: " << ex.what() << "\n";
        return 1;
    }
}

// =====================================================================
// Universal N-player (up to 8-way) Free-For-All Wonder Race runner (`aoe2sim ffa`)
// =====================================================================
int run_ffa(int argc, char** argv) {
    using namespace aoe;
    int seed = 0;
    std::string civ = "generic";
    int players = 8;
    int map_size = 96;
    double seconds = 7200.0, diagnostic_interval = 0.0;
    int rng_seed = 9000;
    std::string out_path;
    std::vector<DuelAgent> agents(8);

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if      (a == "--seed")      seed = std::stoi(next());
        else if (a == "--civ")       civ = next();
        else if (a == "--players")   players = std::max(2, std::min(8, std::stoi(next())));
        else if (a == "--map-size")  map_size = std::stoi(next());
        else if (a == "--seconds")   seconds = std::stod(next());
        else if (a == "--rng")       rng_seed = std::stoi(next());
        else if (a == "--diagnostic-interval") diagnostic_interval = std::stod(next());
        else if (a == "--out")       out_path = next();
        else if (a.size() >= 6 && a.substr(0, 3) == "--p" && a[3] >= '1' && a[3] <= '8' && a[4] == '-') {
            int idx = a[3] - '1';
            std::string sub = a.substr(5);
            DuelAgent& ag = agents[idx];
            if      (sub == "type")      ag.type = next();
            else if (sub == "path")      ag.path = next();
            else if (sub == "micro")     ag.micro_path = next();
            else if (sub == "variant")   ag.variant = next();
            else if (sub == "sims")      ag.sims = std::stoi(next());
            else if (sub == "depth")     ag.depth = std::stoi(next());
            else if (sub == "lookahead") ag.lookahead = std::stod(next());
            else if (sub == "interval")  ag.interval = std::stod(next());
            else if (sub == "particles") ag.particles = std::stoi(next());
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    try {
        rl::A = static_cast<int>(macro_action_names().size());
        MacroEnv::gen_map_size = map_size;
        default_civ() = civ;
        agents.resize(players);
        for (int p = 0; p < players; ++p) agents[p].load(rng_seed + 17 * (p + 1));

        MacroEnv env(seed, seconds, 0.5, false, rl::k_mech, "", players);
        env.enable_wonder(seconds);

        std::vector<Policy> pols;
        pols.reserve(players);
        std::vector<std::mt19937> rngs;
        rngs.reserve(players);
        for (int p = 0; p < players; ++p) {
            pols.push_back(agents[p].make_policy(p + 1));
            rngs.emplace_back(static_cast<uint32_t>(rng_seed + 101 * (p + 1)));
            agents[p].next_decision = 0.0;
        }
        const auto& names = macro_action_names();

        MatchDiagnostics diagnostics(diagnostic_interval);
        // Run until first Wonder completes or horizon expires
        while (env.sim.time + 1e-9 < seconds && env.sim.winner < 0) {
            std::vector<int> acts(players, -1);
            std::vector<bool> due(players, false);
            for (int p = 0; p < players; ++p) {
                due[p] = (agents[p].type != "vec" && env.sim.time + 1e-9 >= agents[p].next_decision);
                if (due[p]) {
                    diagnostics.report(env.sim, players, "select_action", p + 1);
                    env.interval = agents[p].decision_interval();
                    std::swap(env.pol, pols[p]);
                    acts[p] = agents[p].choose(env, rngs[p]);
                    std::swap(env.pol, pols[p]);
                    agents[p].next_decision = env.sim.time + agents[p].decision_interval();
                }
            }
            for (int p = 0; p < players; ++p) {
                if (due[p]) {
                    std::string an = (acts[p] >= 0 && acts[p] < static_cast<int>(names.size())) ? names[acts[p]] : "noop";
                    if (!pols[p].legal(env.sim, an)) an = "noop";
                    pols[p].execute(env.sim, an);
                }
            }
            diagnostics.report(env.sim, players, "tick");
            for (int p = 0; p < players; ++p) pols[p].update(env.sim);
            env.sim.step();
        }

        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        JV p_arr = JV::array();
        std::vector<std::pair<double, int>> rank_keys;
        for (int pid = 1; pid <= players; ++pid) {
            JV ps = player_summary_json(env.sim, pid, seconds);
            ps["controller"] = agents[pid - 1].controller_summary();
            double w_at = env.sim.players[pid].wonder_done_at;
            double fit = ps["fitness"].d_;
            double key = (w_at >= 0) ? (10000.0 - w_at) : fit;
            rank_keys.push_back({key, pid});
            p_arr.push_back(ps);
        }
        std::sort(rank_keys.begin(), rank_keys.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        JV placements = JV::array();
        for (auto& rk : rank_keys) placements.push_back(rk.second);

        JV mkt;
        for (auto& kv : env.sim.market_price) mkt[kv.first] = kv.second;

        JV res;
        res["map"] = "gen_ffa";
        res["map_size"] = map_size;
        res["seed"] = seed;
        res["civ"] = civ;
        res["players"] = players;
        res["horizon"] = seconds;
        res["end_time"] = env.sim.time;
        res["wall_s"] = wall;
        res["winner"] = (env.sim.winner > 0) ? env.sim.winner : rank_keys.front().second;
        res["wonder_winner"] = (env.sim.winner > 0) ? env.sim.winner : 0;
        res["placements"] = placements;
        res["market_final_prices"] = mkt;
        res["seats"] = p_arr;
        res["failed"] = false;

        std::string dumped = res.dump(2) + "\n";
        if (!out_path.empty()) {
            std::ofstream f(out_path);
            if (!f) { std::cerr << "Cannot write " << out_path << "\n"; return 1; }
            f << dumped;
        } else {
            std::cout << dumped;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ffa failed: " << ex.what() << "\n";
        return 1;
    }
}
