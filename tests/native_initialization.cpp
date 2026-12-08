#include "../src/initialization_job.hpp"

#include <chrono>
#include <functional>
#include <future>
#include <iostream>
#include <stdexcept>
#include <system_error>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        using dewarper::Message;
        using dewarper::detail::startInitialization;
        std::function<void()> pending;
        Message failure;
        int completions = 0;
        const auto complete = [&](Message reason) {
            failure = std::move(reason);
            ++completions;
        };
        const auto deferred = [&](auto work) { pending = std::move(work); };
        startInitialization([] { return Message(); }, complete, true, deferred);
        require(completions == 0 && pending, "initialization was published before running");
        pending();
        require(completions == 1 && failure.empty(), "successful initialization failed");
        startInitialization([]() -> Message { throw std::runtime_error("compile failed"); },
                            complete, true, deferred);
        pending();
        require(completions == 2 && failure.english() == "compile failed",
                "worker failure was not published");
        startInitialization([]() -> Message { throw 1; }, complete, true, deferred);
        pending();
        require(completions == 3 && !failure.empty(), "unknown worker failure escaped");
        startInitialization([] { return Message(); }, complete, true,
                            [](auto) {
                                throw std::system_error(std::make_error_code(
                                    std::errc::resource_unavailable_try_again));
                            });
        require(completions == 4 && !failure.empty(), "thread launch left initialization pending");
        startInitialization([] { return Message::verbatim("no adapter"); }, complete, false);
        require(completions == 5 && failure.english() == "no adapter",
                "synchronous failure was lost");
        std::promise<Message> completion;
        auto ready = completion.get_future();
        startInitialization([]() -> Message { throw std::runtime_error("device failed"); },
                            [&](Message reason) { completion.set_value(std::move(reason)); });
        require(ready.wait_for(std::chrono::seconds(2)) == std::future_status::ready,
                "background initialization never notified its waiter");
        require(ready.get().english() == "device failed", "background error changed");
        std::cout << "initialization failure publication checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
