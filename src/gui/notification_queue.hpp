#pragma once

#include <algorithm>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <utility>

namespace dewarper::gui {
class NotificationActions {
  public:
    void add(std::string identifier, std::function<void()> action) {
        if (actions_.size() == maximum)
            actions_.pop_front();
        actions_.emplace_back(std::move(identifier), std::move(action));
    }
    std::function<void()> take(const std::string &identifier) {
        const auto found =
            std::find_if(actions_.begin(), actions_.end(),
                         [&identifier](const auto &entry) { return entry.first == identifier; });
        if (found == actions_.end())
            return {};
        auto action = std::move(found->second);
        actions_.erase(found);
        return action;
    }

  private:
    static constexpr std::size_t maximum = 32;
    std::deque<std::pair<std::string, std::function<void()>>> actions_;
};

class NotificationQueue {
  public:
    using Send = std::function<void(std::optional<bool> markup)>;

    bool submit(Send send) {
        if (markup_) {
            send(markup_);
            return false;
        }
        if (pending_.size() == maximum_pending) {
            auto oldest = std::move(pending_.front());
            pending_.pop_front();
            oldest(std::nullopt);
        }
        pending_.push_back(std::move(send));
        return !std::exchange(querying_, true);
    }

    void resolved(std::optional<bool> markup) {
        markup_ = markup;
        querying_ = false;
        auto pending = std::exchange(pending_, {});
        for (auto &send : pending)
            send(markup);
    }

  private:
    static constexpr std::size_t maximum_pending = 64;
    std::deque<Send> pending_;
    std::optional<bool> markup_;
    bool querying_ = false;
};
} // namespace dewarper::gui
