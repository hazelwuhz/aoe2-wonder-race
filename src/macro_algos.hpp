#pragma once
// Linear softmax actor (+ linear critic) over macro actions, shared by aoe2sim and the live
// viewer library (15 Nov 2026). Weights are written by aoe2sim macroeval --ac-out.
#include "json.hpp"
#include "policy.hpp"
#include <cmath>
#include <string>
#include <vector>

namespace aoe {

struct AcModel {
    int A = 0, F = 0;
    std::vector<double> W, w;
    double beta = 0;
    int logits_pick(MacroEnv& env, bool greedy, PyRandom* rng, std::vector<double>* phi_out, std::vector<int>* legal_out, int* prior_out) const {
        auto phi = macro_features(env);
        auto legal = env.legal_indices();
        int prior = -1;
        {
            auto keep = env.prior_fn;  // the actor must score against the checklist prior, not itself
            env.prior_fn.reset();
            prior = env.prior_index();
            env.prior_fn = keep;
        }
        double m = -1e300;
        std::vector<double> z(A, -1e300);
        for (int a : legal) {
            double v = (a == prior ? beta : 0);
            for (int f = 0; f < F; ++f) v += W[a * F + f] * phi[f];
            z[a] = v;
            m = std::max(m, v);
        }
        int act = legal.empty() ? 0 : legal.front();
        if (greedy) {
            for (int a : legal)
                if (z[a] > z[act]) act = a;
        } else {
            double sum = 0;
            for (int a : legal) sum += std::exp(z[a] - m);
            double u = rng->random() * sum, acc = 0;
            for (int a : legal) {
                acc += std::exp(z[a] - m);
                if (u <= acc) {
                    act = a;
                    break;
                }
            }
        }
        if (phi_out) *phi_out = phi;
        if (legal_out) *legal_out = legal;
        if (prior_out) *prior_out = prior;
        return act;
    }
};


inline bool load_ac(const std::string& path, AcModel& m, bool check_action_names = false) {
    Json d = load_json_file(path);
    if (check_action_names) {
        const auto& names = macro_action_names();
        if (d["action_names"].a.size() != names.size()) return false;
        for (size_t i = 0; i < names.size(); ++i)
            if (d["action_names"].a[i].s != names[i]) return false;
    }
    m.A = static_cast<int>(d["actions"].n);
    m.F = static_cast<int>(d["features"].n);
    m.beta = d["beta"].n;
    m.W.clear();
    m.w.clear();
    for (const Json& x : d["W"].a) m.W.push_back(x.n);
    for (const Json& x : d["w"].a) m.w.push_back(x.n);
    return static_cast<int>(m.W.size()) == m.A * m.F;
}

}  // namespace aoe
