#pragma once

#include <exception>
#include <thread>
#include <vector>

// Join every worker before propagating any error to the caller. The caller may
// add task-specific context before throwing; no partial batch is returned.
template <typename F>
void run_checked_workers(int count, F work) {
    std::vector<std::exception_ptr> errors(count);
    std::vector<std::thread> workers;
    workers.reserve(count);
    try {
        for (int i = 0; i < count; ++i) {
            workers.emplace_back([&, i] {
                try { work(i); }
                catch (...) { errors[i] = std::current_exception(); }
            });
        }
    } catch (...) {
        for (auto& worker : workers) worker.join();
        throw;
    }
    for (auto& worker : workers) worker.join();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}
