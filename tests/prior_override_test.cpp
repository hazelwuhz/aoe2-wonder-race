// Checks the checklist-override counter and the checklist-free tie-break
// (src/prior_override.hpp) without simulator data. Build and run:
//   cmake --build build --target prior_override_test && ./build/prior_override_test
#include "action_trace.hpp"
#include "prior_override.hpp"

#include <cmath>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace aoe;

static int failures = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

static void counts_classify_each_decision() {
    PriorOverrideCounts c;
    c.add({0, 3, 5}, 3, 3, false);   // followed the checklist
    c.add({0, 3, 5}, 3, 5, false);   // overrode it
    c.add({3}, 3, 3, false);         // only one legal action: forced
    c.add({0, 5}, 3, 0, false);      // checklist action not legal
    c.add({0, 3, 5}, 3, 0, true);    // epsilon exploration overrode it
    c.add({0, 3, 5}, 3, 3, true);    // exploration happened to match it
    expect(c.decisions == 6, "six decisions");
    expect(c.prior_illegal == 1, "one decision with an illegal checklist action");
    expect(c.prior_legal == 5, "five with a legal checklist action");
    expect(c.forced == 1, "one forced decision");
    expect(c.choice == 4, "four decisions with a real choice");
    expect(c.overrides == 2, "two overrides");
    expect(c.explored == 2 && c.explored_choice == 2 && c.explored_overrides == 1, "exploration bookkeeping");
    expect(std::fabs(c.override_rate() - 0.5) < 1e-12, "override rate 2/4");
    expect(std::fabs(c.policy_override_rate() - 0.5) < 1e-12, "policy override rate 1/2 without exploration");
}

static void rates_are_undefined_without_choices() {
    PriorOverrideCounts c;
    expect(std::isnan(c.override_rate()), "no decisions gives NaN, not 0");
    c.add({2}, 2, 2, false);
    c.add({1, 4}, 2, 1, false);
    expect(std::isnan(c.override_rate()), "forced and illegal-checklist decisions alone give NaN");
}

static void merge_adds_every_field() {
    PriorOverrideCounts a, b;
    a.add({0, 1}, 1, 0, false);
    b.add({0, 1}, 1, 1, true);
    b.add({1}, 1, 1, false);
    a.merge(b);
    expect(a.decisions == 3 && a.choice == 2 && a.overrides == 1 && a.forced == 1 && a.explored == 1 &&
               a.explored_choice == 1,
           "merge sums the counts");
}

static void uniform_ties_ignore_the_checklist() {
    const std::vector<int> legal = {4, 7, 9, 12};
    const std::vector<double> zeros(legal.size(), 0.0);
    // The checklist version always returns the checklist action on a full tie.
    expect(choose_scored_action(legal, zeros, 9, 1e-12) == 9, "checklist tie-break returns the checklist action");
    // The uniform version spreads a full tie over every legal action.
    std::set<int> seen;
    for (int k = 0; k < 4; ++k) seen.insert(choose_scored_action_uniform_ties(legal, zeros, 1e-12, (k + 0.5) / 4.0));
    expect(seen == std::set<int>(legal.begin(), legal.end()), "uniform tie-break reaches every tied action");
    expect(choose_scored_action_uniform_ties(legal, zeros, 1e-12, 1.0) == 12, "u = 1 is clamped to the last tie");
    expect(choose_scored_action_uniform_ties(legal, zeros, 1e-12, -0.5) == 4, "u < 0 is clamped to the first tie");
    // A strict best is chosen whatever the draw.
    const std::vector<double> scores = {0.0, 0.5, 0.0, 0.2};
    for (double u : {0.0, 0.3, 0.7, 0.99})
        expect(choose_scored_action_uniform_ties(legal, scores, 1e-12, u) == 7, "a strict best wins for any draw");
    // Only the actions within tol of the best are candidates.
    const std::vector<double> near = {1.0, 1.0 - 1e-13, 0.5, 1.0};
    std::set<int> near_seen;
    for (int k = 0; k < 30; ++k)
        near_seen.insert(choose_scored_action_uniform_ties(legal, near, 1e-12, (k + 0.5) / 30.0));
    expect(near_seen == std::set<int>({4, 7, 12}), "ties within tol only");
}

static void starting_bonus_decides_greedy_choice() {
    // Untrained actor (all weights 0): the +2 starting bonus makes the
    // checklist action the greedy pick; with no bonus every action ties.
    const int n_features = 2;
    const std::vector<int> legal = {0, 1, 2};
    const std::vector<double> weights(3 * n_features, 0.0), phi = {0.3, 0.8};
    std::vector<double> logits, probabilities;
    softmax_logits_and_probabilities(weights.data(), n_features, phi.data(), legal, 1, 2.0, logits, probabilities);
    expect(logits[1] == 2.0 && logits[0] == 0.0 && logits[2] == 0.0, "bonus adds only to the checklist logit");
    expect(probabilities[1] > probabilities[0] && probabilities[1] > probabilities[2], "bonus favours the checklist");
    softmax_logits_and_probabilities(weights.data(), n_features, phi.data(), legal, 1, 0.0, logits, probabilities);
    expect(logits[0] == logits[1] && logits[1] == logits[2], "no bonus: every legal action ties");
}

int main() {
    counts_classify_each_decision();
    rates_are_undefined_without_choices();
    merge_adds_every_field();
    uniform_ties_ignore_the_checklist();
    starting_bonus_decides_greedy_choice();
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "prior_override_test: all checks passed\n";
    return 0;
}
