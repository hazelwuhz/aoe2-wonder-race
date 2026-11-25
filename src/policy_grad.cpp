#include "policy_grad.hpp"
#include "policy.hpp"
#include "snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace aoe {
namespace {

constexpr double kPgLr = 1.0;
constexpr double kNaturalAlpha = 0.05;
constexpr double kDamping = 1e-2;
constexpr int kCgIters = 20;
constexpr double kTrpoEps = 0.01;
constexpr double kPpoClip = 0.2;
constexpr double kPpoLr = 0.03;
constexpr int kPpoEpochs = 4;
constexpr double kRidge = 1e-3;
constexpr double kRestrictedEps = 4.5;

struct Episode {
    int A = 0, F = 0;
    std::vector<std::vector<double>> phi;
    std::vector<std::vector<uint8_t>> mask;
    std::vector<int> act, prior;
    std::vector<double> rew;
    int T() const { return static_cast<int>(rew.size()); }
    int P() const { return A * F + 1; }
};

int pack(int a, int f, int F) { return a * F + f; }

void masked_softmax(const std::vector<double>& logits, const std::vector<uint8_t>& mask, std::vector<double>& prob) {
    int A = static_cast<int>(logits.size());
    prob.assign(A, 0);
    double mx = -1e300;
    bool any = false;
    for (int a = 0; a < A; ++a)
        if (mask[a]) {
            any = true;
            mx = std::max(mx, logits[a]);
        }
    if (!any) {
        prob[0] = 1;
        return;
    }
    double sum = 0;
    for (int a = 0; a < A; ++a)
        if (mask[a]) {
            prob[a] = std::exp(logits[a] - mx);
            sum += prob[a];
        }
    if (sum <= 0) {
        prob.assign(A, 0);
        prob[0] = 1;
        return;
    }
    for (int a = 0; a < A; ++a) prob[a] /= sum;
}

void logits_of(const std::vector<double>& W, double beta, const std::vector<double>& phi, int prior, std::vector<double>& logits) {
    int A = static_cast<int>(logits.size());
    int F = static_cast<int>(phi.size());
    for (int a = 0; a < A; ++a) {
        double z = (a == prior ? beta : 0);
        for (int f = 0; f < F; ++f) z += W[pack(a, f, F)] * phi[f];
        logits[a] = z;
    }
}

void score_and_probs(const std::vector<double>& W, double beta, const Episode& ep, int t, std::vector<double>& score,
                     std::vector<double>& prob) {
    std::vector<double> logits(ep.A);
    logits_of(W, beta, ep.phi[t], ep.prior[t], logits);
    masked_softmax(logits, ep.mask[t], prob);
    score.assign(ep.P(), 0);
    int act = ep.act[t];
    for (int a = 0; a < ep.A; ++a) {
        if (!ep.mask[t][a]) continue;
        double d = ((a == act) ? 1.0 : 0.0) - prob[a];
        for (int f = 0; f < ep.F; ++f) score[pack(a, f, ep.F)] = d * ep.phi[t][f];
        if (a == ep.prior[t]) score.back() = d;
    }
}

std::vector<double> reward_to_go(const std::vector<double>& rew) {
    std::vector<double> g(rew.size());
    double run = 0;
    for (int t = static_cast<int>(rew.size()) - 1; t >= 0; --t) {
        run = rew[t] + run;
        g[t] = run;
    }
    return g;
}

bool solve_linear(std::vector<double> a, std::vector<double> b, int n, std::vector<double>& x) {
    // a is n*n row-major. Gaussian elimination with partial pivot.
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::fabs(a[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::fabs(a[r * n + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-14) return false;
        if (piv != col) {
            for (int c = col; c < n; ++c) std::swap(a[col * n + c], a[piv * n + c]);
            std::swap(b[col], b[piv]);
        }
        double div = a[col * n + col];
        for (int c = col; c < n; ++c) a[col * n + c] /= div;
        b[col] /= div;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = a[r * n + col];
            if (f == 0) continue;
            for (int c = col; c < n; ++c) a[r * n + c] -= f * a[col * n + c];
            b[r] -= f * b[col];
        }
    }
    x = b;
    return true;
}

std::vector<double> fit_baseline(const Episode& ep, const std::vector<double>& target) {
    int n = ep.T(), F = ep.F;
    std::vector<double> a(F * F, 0), b(F, 0);
    double scale = std::max(n, 1);
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < F; ++i) {
            b[i] += ep.phi[t][i] * target[t] / scale;
            for (int j = 0; j < F; ++j) a[i * F + j] += ep.phi[t][i] * ep.phi[t][j] / scale;
        }
    }
    for (int i = 0; i < F; ++i) a[i * F + i] += kRidge;
    std::vector<double> w;
    if (!solve_linear(a, b, F, w)) w.assign(F, 0);
    return w;
}

std::string kind_of(const std::string& method) {
    if (method == "full_return") return "full";
    if (method == "reward_to_go") return "rtg";
    return "baseline";
}

void advantages(const Episode& ep, const std::string& kind, std::vector<double>& adv) {
    auto g = reward_to_go(ep.rew);
    double total = 0;
    for (double r : ep.rew) total += r;
    std::vector<double> w;
    if (kind == "baseline") w = fit_baseline(ep, g);
    adv.resize(ep.T());
    for (int t = 0; t < ep.T(); ++t) {
        if (kind == "full") adv[t] = total;
        else if (kind == "rtg") adv[t] = g[t];
        else {
            double pred = 0;
            for (int f = 0; f < ep.F; ++f) pred += w[f] * ep.phi[t][f];
            adv[t] = g[t] - pred;
        }
    }
}

void all_scores(const std::vector<double>& W, double beta, const Episode& ep, std::vector<double>& scores) {
    scores.assign(ep.T() * ep.P(), 0);
    std::vector<double> row, prob;
    for (int t = 0; t < ep.T(); ++t) {
        score_and_probs(W, beta, ep, t, row, prob);
        std::copy(row.begin(), row.end(), scores.begin() + t * ep.P());
    }
}

std::vector<double> batch_gradient(const std::vector<double>& scores, const std::vector<double>& adv, int T, int P) {
    std::vector<double> g(P, 0);
    if (T <= 0) throw std::runtime_error("empty batch");
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < P; ++p) g[p] += scores[t * P + p] * adv[t];
    for (double& x : g) x /= T;
    return g;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
double norm(const std::vector<double>& a) { return std::sqrt(dot(a, a)); }

std::vector<double> fisher_vp(const std::vector<double>& scores, const std::vector<double>& v, int T, int P, double damping) {
    std::vector<double> Sv(T, 0), out(P, 0);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < P; ++p) Sv[t] += scores[t * P + p] * v[p];
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < P; ++p) out[p] += scores[t * P + p] * Sv[t];
    for (int p = 0; p < P; ++p) out[p] = out[p] / std::max(T, 1) + damping * v[p];
    return out;
}

std::vector<double> conjugate_gradient(const std::vector<double>& scores, const std::vector<double>& b, int T, int P, double damping) {
    std::vector<double> x(P, 0), r = b, p = b;
    double rs = dot(r, r);
    if (rs < 1e-10) return x;
    for (int it = 0; it < kCgIters; ++it) {
        auto Ap = fisher_vp(scores, p, T, P, damping);
        double denom = dot(p, Ap);
        if (denom <= 1e-12 || !std::isfinite(denom)) break;
        double alpha = rs / denom;
        for (int i = 0; i < P; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        double rs_new = dot(r, r);
        if (!std::isfinite(rs_new) || rs_new < 1e-10) break;
        double beta = rs_new / rs;
        for (int i = 0; i < P; ++i) p[i] = r[i] + beta * p[i];
        rs = rs_new;
    }
    return x;
}

double mean_kl(const Episode& ep, const std::vector<double>& old_probs, const std::vector<double>& new_probs) {
    double total = 0;
    int A = ep.A;
    for (int t = 0; t < ep.T(); ++t) {
        double row = 0;
        for (int a = 0; a < A; ++a) {
            if (!ep.mask[t][a]) continue;
            double p = std::max(old_probs[t * A + a], 1e-12);
            double q = std::max(new_probs[t * A + a], 1e-12);
            if (p > 0) row += p * std::log(p / q);
        }
        total += row;
    }
    return ep.T() ? total / ep.T() : 0;
}

void fill_probs(const std::vector<double>& W, double beta, const Episode& ep, std::vector<double>& probs) {
    probs.assign(ep.T() * ep.A, 0);
    std::vector<double> logits(ep.A), prob;
    for (int t = 0; t < ep.T(); ++t) {
        logits_of(W, beta, ep.phi[t], ep.prior[t], logits);
        masked_softmax(logits, ep.mask[t], prob);
        std::copy(prob.begin(), prob.end(), probs.begin() + t * ep.A);
    }
}

struct UpdateInfo {
    double grad_norm = 0, step_norm = 0;
    bool accepted = true;
    double kl = 0;
    int backtracks = 0;
    double fraction_clipped = 0;
    std::string note;
};

void apply_update(const std::string& method, std::vector<double>& W, double& beta, const Episode& ep, const std::vector<double>& scores,
                  const std::vector<double>& adv, const std::vector<double>& g, UpdateInfo& info) {
    int P = ep.P();
    std::vector<double> theta(P);
    for (int i = 0; i < P - 1; ++i) theta[i] = W[i];
    theta.back() = beta;
    info.grad_norm = norm(g);
    if (method == "full_return" || method == "reward_to_go" || method == "baseline") {
        if (!std::isfinite(info.grad_norm)) {
            info.note = "nonfinite gradient";
            info.accepted = false;
            return;
        }
        for (int i = 0; i < P; ++i) theta[i] += kPgLr * g[i];
        info.step_norm = kPgLr * info.grad_norm;
        info.note = "likelihood-ratio ascent step_size 1";
    } else if (method == "natural") {
        if (info.grad_norm < 1e-12) {
            info.note = "zero gradient";
            return;
        }
        auto direction = conjugate_gradient(scores, g, ep.T(), P, kDamping);
        std::vector<double> delta(P);
        for (int i = 0; i < P; ++i) delta[i] = kNaturalAlpha * direction[i];
        if (!std::isfinite(norm(delta))) {
            info.note = "nonfinite natural step";
            info.accepted = false;
            return;
        }
        for (int i = 0; i < P; ++i) theta[i] += delta[i];
        info.step_norm = norm(delta);
        info.note = "natural gradient (F + damping I) x = g, alpha 0.05, damping 0.01";
    } else if (method == "restricted_actor") {
        double nrm = norm(g);
        double length = std::sqrt(2.0 * kRestrictedEps);
        if (nrm < 1e-12 || !std::isfinite(nrm)) {
            info.step_norm = 0;
            info.note = "restricted gradient length 0";
        } else {
            for (int i = 0; i < P; ++i) theta[i] += length * g[i] / nrm;
            info.step_norm = length;
            info.note = "restricted step sqrt(2*4.5) * g/||g|| on the baseline likelihood-ratio gradient";
        }
    } else if (method == "trpo") {
        info.note = "TRPO conjugate-gradient trust region, mean KL(old||new) <= 0.01";
        if (info.grad_norm < 1e-12) {
            info.note += " zero gradient";
            info.accepted = false;
            return;
        }
        auto direction = conjugate_gradient(scores, g, ep.T(), P, kDamping);
        auto f_dir = fisher_vp(scores, direction, ep.T(), P, 0.0);
        double quad = dot(direction, f_dir);
        if (quad <= 1e-12 || !std::isfinite(quad)) {
            info.note += " fisher quadratic not positive";
            info.accepted = false;
            return;
        }
        double scale = std::sqrt(2.0 * kTrpoEps / quad);
        std::vector<double> full(P);
        for (int i = 0; i < P; ++i) full[i] = scale * direction[i];
        std::vector<double> old_probs;
        fill_probs(W, beta, ep, old_probs);
        double surrogate_old = 0;
        for (double a : adv) surrogate_old += a;
        surrogate_old /= std::max(ep.T(), 1);
        double step_frac = 1;
        bool ok = false;
        std::vector<double> chosen = theta;
        for (int k = 0; k <= 10; ++k) {
            std::vector<double> cand(P);
            bool finite = true;
            for (int i = 0; i < P; ++i) {
                cand[i] = theta[i] + step_frac * full[i];
                if (!std::isfinite(cand[i])) finite = false;
            }
            if (!finite) {
                step_frac *= 0.5;
                continue;
            }
            std::vector<double> Wn(W.size());
            for (int i = 0; i < P - 1; ++i) Wn[i] = cand[i];
            double bn = cand.back();
            std::vector<double> new_probs;
            fill_probs(Wn, bn, ep, new_probs);
            double surrogate = 0;
            for (int t = 0; t < ep.T(); ++t) {
                double taken = new_probs[t * ep.A + ep.act[t]];
                double old = std::max(old_probs[t * ep.A + ep.act[t]], 1e-12);
                surrogate += (taken / old) * adv[t];
            }
            surrogate /= std::max(ep.T(), 1);
            double kl = mean_kl(ep, old_probs, new_probs);
            info.backtracks = k;
            info.kl = kl;
            if (kl <= kTrpoEps + 1e-8 && surrogate >= surrogate_old - 1e-8 && std::isfinite(kl)) {
                chosen = cand;
                ok = true;
                info.step_norm = step_frac * norm(full);
                break;
            }
            step_frac *= 0.5;
        }
        info.accepted = ok;
        if (!ok) {
            info.note += " line search rejected every step";
            info.step_norm = 0;
            return;
        }
        theta = chosen;
        info.note += " accepted";
    } else if (method == "ppo") {
        info.note = "PPO clipped probability ratio, clip 0.2, Adam lr 0.03, 4 epochs";
        std::vector<double> old_taken(ep.T());
        {
            std::vector<double> pr;
            fill_probs(W, beta, ep, pr);
            for (int t = 0; t < ep.T(); ++t) old_taken[t] = pr[t * ep.A + ep.act[t]];
        }
        std::vector<double> m(P, 0), v(P, 0);
        int adam_t = 0;
        for (int epoch = 0; epoch < kPpoEpochs; ++epoch) {
            std::vector<double> Wn(W.size());
            for (int i = 0; i < P - 1; ++i) Wn[i] = theta[i];
            double bn = theta.back();
            std::vector<double> grad(P, 0);
            int clipped = 0;
            for (int t = 0; t < ep.T(); ++t) {
                std::vector<double> row, prob;
                score_and_probs(Wn, bn, ep, t, row, prob);
                double taken = prob[ep.act[t]];
                double ratio = taken / std::max(old_taken[t], 1e-12);
                bool bind = (adv[t] > 0 && ratio > 1 + kPpoClip) || (adv[t] < 0 && ratio < 1 - kPpoClip);
                double weight = bind ? 0 : ratio * adv[t];
                if (bind) ++clipped;
                for (int p = 0; p < P; ++p) grad[p] += row[p] * weight;
            }
            for (double& x : grad) x /= std::max(ep.T(), 1);
            info.fraction_clipped = clipped / std::max(double(ep.T()), 1.0);
            if (!std::isfinite(norm(grad))) {
                info.accepted = false;
                info.note += " nonfinite";
                return;
            }
            ++adam_t;
            for (int i = 0; i < P; ++i) {
                m[i] = 0.9 * m[i] + 0.1 * grad[i];
                v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i];
                double mh = m[i] / (1 - std::pow(0.9, adam_t));
                double vh = v[i] / (1 - std::pow(0.999, adam_t));
                theta[i] += kPpoLr * mh / (std::sqrt(vh) + 1e-8);
            }
        }
        std::vector<double> start(P);
        for (int i = 0; i < P - 1; ++i) start[i] = W[i];
        start.back() = beta;
        std::vector<double> diff(P);
        for (int i = 0; i < P; ++i) diff[i] = theta[i] - start[i];
        info.step_norm = norm(diff);
    } else {
        throw std::runtime_error("unknown policy gradient " + method);
    }
    for (int i = 0; i < P - 1; ++i) W[i] = theta[i];
    beta = theta.back();
}

}  // namespace

void run_one_policy_gradient(const std::string& method, int seed, double seconds, double tick, bool legacy,
                             const std::string& map, const std::string& mechanics_path, int n_players) {
    static const char* kOk[] = {"full_return", "reward_to_go", "baseline", "natural", "trpo", "ppo", "restricted_actor"};
    bool known = false;
    for (const char* name : kOk)
        if (method == name) known = true;
    if (!known) throw std::runtime_error("unknown policy gradient " + method);

    MacroEnv env(seed, seconds, tick, legacy, mechanics_path, map, n_players);
    env.interval = 30;
    env.enable_wonder(seconds);
    int A = static_cast<int>(macro_action_names().size());
    auto phi0 = macro_features(env);
    int F = static_cast<int>(phi0.size());
    std::vector<double> W(A * F, 0);
    double beta = 0;
    PyRandom rng(static_cast<long long>(seed) + 1);
    Episode ep;
    ep.A = A;
    ep.F = F;
    while (!env.done && env.sim.time + 1e-9 < seconds) {
        auto phi = macro_features(env);
        auto legal = env.legal_indices();
        int prior = env.prior_index();
        std::vector<uint8_t> mask(A, 0);
        for (int a : legal) mask[a] = 1;
        std::vector<double> logits(A), prob;
        logits_of(W, beta, phi, prior, logits);
        masked_softmax(logits, mask, prob);
        double u = rng.random(), acc = 0;
        int act = legal.empty() ? 0 : legal.front();
        for (int a : legal) {
            acc += prob[a];
            if (u <= acc) {
                act = a;
                break;
            }
        }
        double rew = env.step(act);
        ep.phi.push_back(std::move(phi));
        ep.mask.push_back(std::move(mask));
        ep.act.push_back(act);
        ep.prior.push_back(prior);
        ep.rew.push_back(rew);
    }
    const Player& pl = env.sim.players[1];
    int nv = 0;
    for (int id : env.sim.villagers.order)
        if (const Villager* v = env.sim.villagers.get(id); v && v->owner == 1) ++nv;
    int wonders = 0;
    for (int id : env.sim.world.buildings.order) {
        const Building* b = env.sim.world.buildings.get(id);
        if (b && b->owner == 1 && b->kind == "wonder" && b->complete()) ++wonders;
    }
    std::cout << "method " << method << "\n";
    std::cout << "age " << pl.age << "\n";
    std::cout << "villagers " << nv << "\n";
    std::cout << "population " << env.sim.population(1) << "\n";
    std::cout << "pop_cap " << env.sim.pop_cap(1) << "\n";
    std::cout << "wonder_done ";
    if (pl.wonder_done_at < 0) std::cout << "none\n";
    else std::cout << pl.wonder_done_at << "\n";
    std::cout << "town_center " << ([&] {
        for (int id : env.sim.world.buildings.order) {
            const Building* b = env.sim.world.buildings.get(id);
            if (b && b->owner == 1 && b->kind == "town_center" && b->complete()) return 1;
        }
        return 0;
    }()) << "\n";
    std::cout << "wonder_buildings " << wonders << "\n";
    if (ep.T() == 0) {
        std::cout << "update " << method << " empty\n";
        std::cout << "grad_norm 0\nstep_norm 0\n";
        write_end_snapshot_if_set(env.sim);
        return;
    }
    std::vector<double> adv, scores;
    advantages(ep, kind_of(method), adv);
    all_scores(W, beta, ep, scores);
    auto g = batch_gradient(scores, adv, ep.T(), ep.P());
    UpdateInfo info;
    apply_update(method, W, beta, ep, scores, adv, g, info);
    std::cout << "update " << method << "\n";
    std::cout << "grad_norm " << info.grad_norm << "\n";
    std::cout << "step_norm " << info.step_norm << "\n";
    std::cout << "update_note " << info.note << "\n";
    if (method == "trpo") {
        std::cout << "trpo_accepted " << (info.accepted ? 1 : 0) << "\n";
        std::cout << "trpo_kl " << info.kl << "\n";
        std::cout << "trpo_backtracks " << info.backtracks << "\n";
    }
    if (method == "ppo") std::cout << "ppo_fraction_clipped " << info.fraction_clipped << "\n";
    std::cout << "steps " << ep.T() << "\n";
    write_end_snapshot_if_set(env.sim);
}

}  // namespace aoe
