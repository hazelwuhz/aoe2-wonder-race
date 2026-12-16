#include "game_ledger.hpp"

#include <iostream>
#include <string>

int main() {
    using namespace aoe::ledger;
    if (!start_game(Train, 7200) || !start_game(Select, 7200)) return 1;
    set_train_cap(2);
    if (start_game(Train, 3600)) {
        std::cerr << "a third train game was played after the cap\n";
        return 1;
    }
    if (state().refused != 1 || state().games[Train] != 1 || state().games[Select] != 1) return 1;
    if (!start_game(Eval, 7200)) {
        std::cerr << "the train cap refused an evaluation game\n";
        return 1;
    }
    const std::string json = to_json();
    if (json.find("\"train\":1") == std::string::npos || json.find("\"select\":1") == std::string::npos ||
        json.find("\"eval\":1") == std::string::npos || json.find("\"refused\":1") == std::string::npos ||
        json.find("\"process_cpu_s\":") == std::string::npos) {
        std::cerr << json << "\n";
        return 1;
    }
    Phase parsed;
    if (!parse_phase("replay", parsed) || parsed != Replay || parse_phase("cpu", parsed)) return 1;
    std::cout << "game ledger counts games and refuses only train games over the cap\n";
    return 0;
}
