#include "../src/gui/notification_queue.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        using dewarper::gui::NotificationQueue;
        NotificationQueue queue;
        std::vector<int> sent;
        const auto notification = [&](int id, std::optional<bool> expected) {
            return [&, id, expected](std::optional<bool> markup) {
                require(markup == expected, "wrong notification escaping policy");
                sent.push_back(id);
            };
        };
        require(queue.submit(notification(1, true)), "first notification must query capabilities");
        require(!queue.submit(notification(2, true)), "only one query may be in flight");
        require(sent.empty(), "notification sent before capabilities arrived");
        queue.resolved(true);
        require(sent == std::vector<int>({1, 2}), "notifications delivered out of order");
        require(!queue.submit(notification(3, true)), "known capabilities were queried again");
        require(sent.back() == 3, "ready notification was not sent");

        NotificationQueue unavailable;
        require(unavailable.submit(notification(4, std::nullopt)), "missing initial query");
        require(!unavailable.submit(notification(5, std::nullopt)), "duplicate failed query");
        unavailable.resolved(std::nullopt);
        require(sent == std::vector<int>({1, 2, 3, 4, 5}), "failure did not drain to fallback");
        require(unavailable.submit(notification(6, false)), "failed query must allow a retry");
        unavailable.resolved(false);
        require(!unavailable.submit(notification(7, false)), "plain text capability not retained");
        require(sent.back() == 7, "plain text notification not sent");

        NotificationQueue bounded;
        int waiting = 0, fallback = 0;
        std::vector<int> bounded_order;
        for (int i = 0; i < 100; ++i)
            bounded.submit([&, i](std::optional<bool> markup) {
                bounded_order.push_back(i);
                if (markup)
                    ++waiting;
                else
                    ++fallback;
            });
        require(waiting == 0 && fallback == 36, "pending notifications were not bounded");
        bounded.resolved(true);
        require(waiting == 64, "bounded queue lost pending notifications");
        for (int index = 0; index < 100; ++index)
            require(bounded_order.at(index) == index, "queue overflow changed notification order");

        using dewarper::gui::NotificationActions;
        NotificationActions actions;
        std::vector<std::string> identifiers;
        int clicked = -1;
        for (int index = 0; index < 40; ++index) {
            identifiers.push_back(std::to_string(index * 7919 % 1000) + "-" +
                                  std::to_string(index));
            actions.add(identifiers.back(), [&clicked, index] { clicked = index; });
        }
        for (int index = 0; index < 8; ++index)
            require(!actions.take(identifiers[index]),
                    "an old notification kept its click action past the limit");
        for (int index = 39; index >= 8; --index) {
            const auto action = actions.take(identifiers[index]);
            require(bool(action), "a recent notification lost its click action");
            action();
            require(clicked == index, "a click ran another notification's action");
        }
        require(!actions.take(identifiers[39]),
                "a notification's click action was kept after it ran");
        std::cout << "notification capability ordering and click action checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
