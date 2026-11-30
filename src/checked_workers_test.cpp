#include "checked_workers.hpp"

#include <atomic>
#include <stdexcept>
#include <string>

int main() {
    std::atomic<int> completed{0};
    bool caught = false;
    try {
        run_checked_workers(4, [&](int i) {
            ++completed;
            if (i == 2) throw std::runtime_error("deliberate worker failure");
        });
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "deliberate worker failure";
    }
    if (!caught || completed != 4) return 1;
    run_checked_workers(3, [&](int) { ++completed; });
    return completed == 7 ? 0 : 1;
}
