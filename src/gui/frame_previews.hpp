#pragma once
#include "preview_cache.hpp"
#include <list>
#include <map>
#include <optional>

namespace dewarper::gui {
class PreviewPixelMemory {
  public:
    void retain(const PreparedPreview &preview) {
        visit(preview, [this](const cv::Mat &pixels) {
            auto &allocation = allocations_[pixels.datastart];
            if (allocation.references++ == 0) {
                allocation.bytes = pixels.dataend - pixels.datastart;
                bytes_ += allocation.bytes;
            }
        });
    }
    void release(const PreparedPreview &preview) {
        visit(preview, [this](const cv::Mat &pixels) {
            const auto found = allocations_.find(pixels.datastart);
            if (found != allocations_.end() && --found->second.references == 0) {
                bytes_ -= found->second.bytes;
                allocations_.erase(found);
            }
        });
    }
    std::size_t bytes() const { return bytes_; }

  private:
    template <class Visitor> static void visit(const PreparedPreview &preview, Visitor visitor) {
        for (const auto *pixels : {&preview.bgr, &preview.alpha, &preview.rgb})
            if (!pixels->empty())
                visitor(*pixels);
    }
    struct Allocation {
        std::size_t references = 0, bytes = 0;
    };
    std::map<const void *, Allocation> allocations_;
    std::size_t bytes_ = 0;
};

template <class Key> class FramePreviews {
  public:
    using Map = std::map<Key, PreparedPreview>;
    using const_iterator = typename Map::const_iterator;
    explicit FramePreviews(PreviewPixelMemory &memory) : memory_(memory) {}
    ~FramePreviews() { clear(); }
    FramePreviews(const FramePreviews &) = delete;
    FramePreviews &operator=(const FramePreviews &) = delete;
    auto begin() const { return previews_.begin(); }
    auto end() const { return previews_.end(); }
    auto find(const Key &key) const { return previews_.find(key); }
    const PreparedPreview &at(const Key &key) const { return previews_.at(key); }
    auto count(const Key &key) const { return previews_.count(key); }
    auto size() const { return previews_.size(); }
    bool empty() const { return previews_.empty(); }
    void set(const Key &key, PreparedPreview preview) {
        erase(key);
        previews_.emplace(key, preview);
        memory_.retain(preview);
        bytes_ += logicalBytes(preview);
        recent_.push_back(key);
        positions_[key] = std::prev(recent_.end());
    }
    void touch(const Key &key) {
        const auto found = positions_.find(key);
        if (found != positions_.end())
            recent_.splice(recent_.end(), recent_, found->second);
    }
    const_iterator erase(const_iterator found) {
        if (found == previews_.end())
            return found;
        memory_.release(found->second);
        bytes_ -= logicalBytes(found->second);
        recent_.erase(positions_.at(found->first));
        positions_.erase(found->first);
        return previews_.erase(found);
    }
    void erase(const Key &key) { erase(previews_.find(key)); }
    void showsAlso(const Key &key, const std::shared_ptr<const Document> &document) {
        const auto found = previews_.find(key);
        if (found != previews_.end() && found->second.source)
            found->second.source->shows = document;
    }
    void clear() {
        for (const auto &[key, preview] : previews_)
            memory_.release(preview);
        previews_.clear();
        recent_.clear();
        positions_.clear();
        bytes_ = 0;
    }
    void trim(std::size_t budget, const std::optional<Key> &pinned) {
        for (auto oldest = recent_.begin();
             bytes_ > budget && previews_.size() > 1 && oldest != recent_.end();) {
            const auto key = *oldest++;
            if (!pinned || key != *pinned)
                erase(key);
        }
    }
    std::size_t logicalBytes() const { return bytes_; }

  private:
    static std::size_t logicalBytes(const PreparedPreview &preview) {
        return preview.bgr.total() * preview.bgr.elemSize() +
               preview.alpha.total() * preview.alpha.elemSize() +
               preview.rgb.total() * preview.rgb.elemSize();
    }
    PreviewPixelMemory &memory_;
    Map previews_;
    std::list<Key> recent_;
    std::map<Key, typename std::list<Key>::iterator> positions_;
    std::size_t bytes_ = 0;
};
} // namespace dewarper::gui
