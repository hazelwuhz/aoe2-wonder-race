#pragma once
// One policy decision for later action analysis. Scores are present only when
// the policy defines a value for every legal action. A checklist or a uniform
// draw leaves them unset.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace aoe {

enum class ActionScoreKind { Undefined, QValue, Probability };

struct LegalActionScore {
    int action = -1;
    bool defined = false;
    double value = 0;
};

struct ActionDecisionTrace {
    std::string checkpoint;
    int map_seed = 0;
    int game_tick = 0;
    int player = 0;
    double epsilon = 0;
    int chosen = -1;
    ActionScoreKind kind = ActionScoreKind::Undefined;
    std::vector<LegalActionScore> legal;
    bool has_logits = false;
    std::vector<double> logits;
};

inline const char* action_score_kind_name(ActionScoreKind kind) {
    if (kind == ActionScoreKind::QValue) return "q";
    if (kind == ActionScoreKind::Probability) return "probability";
    return "";
}

inline void tabular_q_values(const double* q_table, int state, int n_actions,
                             const std::vector<int>& legal, std::vector<double>& scores) {
    scores.resize(legal.size());
    const double* row = q_table + static_cast<size_t>(state) * static_cast<size_t>(n_actions);
    for (size_t j = 0; j < legal.size(); ++j) scores[j] = row[legal[j]];
}

inline void linear_q_values(const double* weights, int n_features, const double* phi,
                            const std::vector<int>& legal, std::vector<double>& scores) {
    scores.resize(legal.size());
    for (size_t j = 0; j < legal.size(); ++j) {
        const double* row = weights + static_cast<size_t>(legal[j]) * static_cast<size_t>(n_features);
        double q = 0;
        for (int i = 0; i < n_features; ++i) q += row[i] * phi[i];
        scores[j] = q;
    }
}

// Prior wins when its score is within tol of the best legal score. The -1e18
// floor matches the existing Q policies, including their treatment of values
// below that floor.
inline int choose_scored_action(const std::vector<int>& legal, const std::vector<double>& scores,
                                int prior, double tol) {
    double best = -1e18;
    for (double score : scores) best = std::max(best, score);
    for (size_t j = 0; j < legal.size(); ++j) {
        if (legal[j] == prior && scores[j] >= best - tol) return prior;
    }
    int best_j = 0;
    double best_v = -1e18;
    for (size_t j = 0; j < scores.size(); ++j) {
        if (scores[j] > best_v) {
            best_v = scores[j];
            best_j = static_cast<int>(j);
        }
    }
    return legal[best_j];
}

inline void softmax_logits_and_probabilities(const double* weights, int n_features, const double* phi,
                                             const std::vector<int>& legal, int prior, double prior_bonus,
                                             std::vector<double>& logits, std::vector<double>& probabilities) {
    logits.assign(legal.size(), 0.0);
    probabilities.assign(legal.size(), 0.0);
    if (legal.empty()) return;
    double maximum = 0;
    for (size_t j = 0; j < legal.size(); ++j) {
        const double* row = weights + static_cast<size_t>(legal[j]) * static_cast<size_t>(n_features);
        double logit = legal[j] == prior ? prior_bonus : 0.0;
        for (int i = 0; i < n_features; ++i) logit += row[i] * phi[i];
        logits[j] = logit;
        if (j == 0 || logit > maximum) maximum = logit;
    }
    double sum = 0;
    for (size_t j = 0; j < logits.size(); ++j) {
        probabilities[j] = std::exp(logits[j] - maximum);
        sum += probabilities[j];
    }
    for (double& probability : probabilities) probability /= sum;
}

inline void softmax_probabilities(const double* weights, int n_features, const double* phi,
                                  const std::vector<int>& legal, int prior, double prior_bonus,
                                  std::vector<double>& probabilities) {
    std::vector<double> logits;
    softmax_logits_and_probabilities(weights, n_features, phi, legal, prior, prior_bonus, logits, probabilities);
}

inline ActionDecisionTrace make_action_trace(const std::string& checkpoint, int map_seed, int game_tick,
                                             int player, const std::vector<int>& legal, int chosen,
                                             ActionScoreKind kind, const std::vector<double>* scores,
                                             double epsilon, const std::vector<double>* logits = nullptr) {
    ActionDecisionTrace row;
    row.checkpoint = checkpoint;
    row.map_seed = map_seed;
    row.game_tick = game_tick;
    row.player = player;
    row.epsilon = epsilon;
    row.chosen = chosen;
    if (kind != ActionScoreKind::Undefined && (!scores || scores->size() != legal.size()))
        kind = ActionScoreKind::Undefined;
    row.kind = kind;
    row.legal.resize(legal.size());
    for (size_t j = 0; j < legal.size(); ++j) {
        row.legal[j].action = legal[j];
        if (kind != ActionScoreKind::Undefined) {
            row.legal[j].defined = true;
            row.legal[j].value = (*scores)[j];
        }
    }
    if (kind == ActionScoreKind::Probability && logits && logits->size() == legal.size()) {
        row.has_logits = true;
        row.logits = *logits;
    }
    return row;
}

}  // namespace aoe
