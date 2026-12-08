#pragma once

#include "dewarper/messages.hpp"
#include <exception>
#include <string>
#include <thread>
#include <utility>

namespace dewarper::detail {
struct InitializationThread {
    template <typename Work> void operator()(Work work) const {
        std::thread worker(std::move(work));
        try {
            worker.detach();
        } catch (...) {
            worker.join();
        }
    }
};

template <typename Work, typename Complete, typename Launch = InitializationThread>
void startInitialization(Work work, Complete complete, bool background = true, Launch launch = {}) {
    auto run = [work = std::move(work), complete]() mutable {
        Message failure;
        try {
            failure = work();
        } catch (const std::exception &error) {
            failure = describe(error);
        } catch (...) {
            failure = Message("GPU initialization failed");
        }
        complete(std::move(failure));
    };
    if (!background) {
        run();
        return;
    }
    try {
        launch(std::move(run));
    } catch (const std::exception &error) {
        complete(describe(error));
    } catch (...) {
        complete(Message("GPU initialization could not start"));
    }
}
} // namespace dewarper::detail
