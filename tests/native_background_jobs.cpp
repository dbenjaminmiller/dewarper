#include "../src/gui/background_job.hpp"
#include <wx/app.h>
#include <wx/init.h>
#include <chrono>
#include <iostream>

using dewarper::gui::BackgroundJobs;
using dewarper::gui::WorkerChannel;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        wxInitializer initialized;
        require(bool(initialized), "wx initialization failed");
        std::atomic<int> completed{0};
        int delivered = 0;
        auto receiver = std::make_unique<wxEvtHandler>();
        receiver->Bind(wxEVT_THREAD, [&](wxThreadEvent &) { ++delivered; });
        auto channel = std::make_shared<WorkerChannel>(receiver.get());
        require(channel->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD)),
                "connected channel dropped an event");
        wxTheApp->ProcessPendingEvents();
        require(delivered == 1, "event was not delivered to the live handler");

        wxEvtHandler retry_receiver;
        auto previous_attempt = std::make_shared<WorkerChannel>(&retry_receiver);
        auto current_attempt = std::make_shared<WorkerChannel>(&retry_receiver);
        int accepted = 0, stale = 0;
        retry_receiver.Bind(wxEVT_THREAD, [&](wxThreadEvent &event) {
            if (current_attempt->accepts(event))
                ++accepted;
            else
                ++stale;
        });
        previous_attempt->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD));
        previous_attempt->disconnect();
        current_attempt->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD));
        wxTheApp->ProcessPendingEvents();
        require(accepted == 1 && stale == 1,
                "Retry did not reject a queued result from the previous attempt");

        current_attempt->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD));
        current_attempt->disconnect();
        wxTheApp->ProcessPendingEvents();
        require(accepted == 1 && stale == 2,
                "Disconnected channel accepted a queued result without a replacement job");
        current_attempt = std::make_shared<WorkerChannel>(&retry_receiver);
        current_attempt->cancel();
        current_attempt->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD));
        wxTheApp->ProcessPendingEvents();
        require(accepted == 2, "Manual cancellation discarded its completion event");

        std::mutex gate_mutex;
        std::condition_variable gate_changed;
        bool release = false;
        {
            BackgroundJobs jobs;
            jobs.launch(channel, [&, channel] {
                std::unique_lock<std::mutex> lock(gate_mutex);
                gate_changed.wait(lock, [&] { return release; });
                require(channel->isCancelled(), "close did not cancel the running job");
                require(!channel->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD)),
                        "disconnected channel posted after handler destruction");
                ++completed;
            });
            const auto started = std::chrono::steady_clock::now();
            channel->disconnect();
            receiver.reset();
            require(completed == 0, "the blocked job unexpectedly finished");
            require(std::chrono::steady_clock::now() - started < std::chrono::milliseconds(250),
                    "window disconnection waited for the running job");

            for (int iteration = 0; iteration < 128; ++iteration) {
                auto target = std::make_unique<wxEvtHandler>();
                auto delivery = std::make_shared<WorkerChannel>(target.get());
                jobs.launch(delivery, [delivery, &completed] {
                    for (int event = 0; event < 128 && !delivery->isCancelled(); ++event)
                        delivery->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD));
                    ++completed;
                });
                if (iteration % 2)
                    std::this_thread::yield();
                delivery->disconnect();
                target.reset();
                require(!delivery->post(std::make_unique<wxThreadEvent>(wxEVT_THREAD)),
                        "closed handler accepted a new event");
            }
            jobs.shutdown();
            require(!jobs.waitUntilIdle(std::chrono::milliseconds(50)),
                    "a blocked job was counted as finished");
            {
                std::lock_guard<std::mutex> lock(gate_mutex);
                release = true;
            }
            gate_changed.notify_all();
            require(jobs.waitUntilIdle(std::chrono::seconds(30)),
                    "finished jobs were still counted as running");
            require(completed == 129, "a job was counted as finished before it returned");
        }
        require(completed == 129, "background registry lost a job");

        {
            BackgroundJobs jobs;
            std::mutex hold;
            std::condition_variable changed;
            bool first_done = false, later_done = false;
            std::atomic<int> after{0};
            const auto until = [&](const bool &done) {
                return [&hold, &changed, &done] {
                    std::unique_lock<std::mutex> lock(hold);
                    changed.wait(lock, [&] { return done; });
                };
            };
            const auto end = [&](bool &done) {
                {
                    std::lock_guard<std::mutex> lock(hold);
                    done = true;
                }
                changed.notify_all();
            };
            const auto unconnected = [] { return std::make_shared<WorkerChannel>(nullptr); };
            jobs.launch(unconnected(), until(first_done));
            jobs.launch(unconnected(), until(first_done), dewarper::gui::JobPlace::Images);
            jobs.afterRunningJobs([&] { ++after; });
            jobs.launch(unconnected(), until(later_done));
            require(after == 0, "what waited for the running jobs was called before they ended");
            end(first_done);
            const auto waited = std::chrono::steady_clock::now();
            while (after == 0 &&
                   std::chrono::steady_clock::now() - waited < std::chrono::seconds(30))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            require(after == 1, "what waited for the running jobs waited for a later one");
            end(later_done);
            require(jobs.waitUntilIdle(std::chrono::seconds(30)), "the later job did not end");
            jobs.afterRunningJobs([&] { ++after; });
            require(after == 2, "with no job running, what waited was not called at once");
        }
        for (const bool destroyed : {false, true}) {
            std::atomic<bool> registered{false}, called{false};
            {
                BackgroundJobs jobs;
                jobs.launch(
                    std::make_shared<WorkerChannel>(nullptr),
                    [&] {
                        while (!registered)
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    },
                    dewarper::gui::JobPlace::Images);
                jobs.afterRunningJobs([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                    called = true;
                });
                registered = true;
                if (!destroyed)
                    require(jobs.waitUntilIdle(std::chrono::seconds(30)) && called,
                            "the jobs were idle while what waited for them still ran");
            }
            require(called, "the registry ended while what waited for its jobs still ran");
        }
        wxTheApp->ProcessPendingEvents();
        std::cout << "PASS: live delivery, superseded-event rejection, 128 close/post races, "
                     "post-close rejection, "
                     "nonblocking disconnection/shutdown, bounded waits for idle, cancellation, "
                     "reaper completion and calls after the running jobs, waited for\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "background job check: " << error.what() << '\n';
        return 1;
    }
}
