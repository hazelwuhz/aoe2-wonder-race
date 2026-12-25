#pragma once
// How often a learned or searching policy departs from the hand-written
// macro-action checklist ("the prior", MacroEnv::prior_index()).
//
// One decision is one macro-action choice, made every decision interval
// (20 s by default) during a game. A decision counts as an override when the
// chosen macro-action differs from the one the checklist would have picked in
// the same state. Decisions where the checklist's action is not legal are
// counted separately, because any choice there differs from the checklist
// without the policy having overridden anything. Decisions with only one legal
// action are counted separately too, because the policy had no choice.
//
// Header-only, so tests/prior_override_test.cpp needs no simulator data.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace aoe {

struct PriorOverrideCounts {
    int decisions = 0;              // every macro decision
    int prior_illegal = 0;          // checklist action was not legal
    int prior_legal = 0;            // checklist action was legal
    int forced = 0;                 // checklist action legal and the only legal action
    int choice = 0;                 // checklist action legal and at least one alternative
    int overrides = 0;              // choice decisions where chosen != checklist action
    int explored = 0;               // epsilon exploration chose the action (training only)
    int explored_choice = 0;        // choice decisions decided by exploration
    int explored_overrides = 0;     // overrides decided by exploration

    void add(const std::vector<int>& legal, int prior, int chosen, bool was_explored) {
        ++decisions;
        if (was_explored) ++explored;
        const bool legal_prior = std::find(legal.begin(), legal.end(), prior) != legal.end();
        if (!legal_prior) {
            ++prior_illegal;
            return;
        }
        ++prior_legal;
        if (legal.size() <= 1) {
            ++forced;
            return;
        }
        ++choice;
        if (was_explored) ++explored_choice;
        if (chosen != prior) {
            ++overrides;
            if (was_explored) ++explored_overrides;
        }
    }

    void merge(const PriorOverrideCounts& o) {
        decisions += o.decisions;
        prior_illegal += o.prior_illegal;
        prior_legal += o.prior_legal;
        forced += o.forced;
        choice += o.choice;
        overrides += o.overrides;
        explored += o.explored;
        explored_choice += o.explored_choice;
        explored_overrides += o.explored_overrides;
    }

    // Share of choice decisions (checklist action legal, at least one
    // alternative) where the policy chose something else. NaN when none.
    double override_rate() const {
        return choice > 0 ? static_cast<double>(overrides) / choice : std::nan("");
    }

    // The same share, leaving out decisions made by epsilon exploration, so a
    // training run's rate reflects the policy rather than its random draws.
    double policy_override_rate() const {
        const int n = choice - explored_choice;
        return n > 0 ? static_cast<double>(overrides - explored_overrides) / n : std::nan("");
    }
};

// Best legal action by score with ties (within tol of the best) broken
// uniformly by u in [0, 1), so the checklist gets no special treatment.
// choose_scored_action() in action_trace.hpp is the checklist-favouring version.
inline int choose_scored_action_uniform_ties(const std::vector<int>& legal, const std::vector<double>& scores,
                                             double tol, double u) {
    double best = -1e18;
    for (double score : scores) best = std::max(best, score);
    std::vector<int> tied;
    for (size_t j = 0; j < legal.size() && j < scores.size(); ++j)
        if (scores[j] >= best - tol) tied.push_back(legal[j]);
    if (tied.empty()) return legal.empty() ? 0 : legal.front();
    u = std::min(std::max(u, 0.0), std::nextafter(1.0, 0.0));
    return tied[static_cast<size_t>(u * static_cast<double>(tied.size()))];
}

}  // namespace aoe
