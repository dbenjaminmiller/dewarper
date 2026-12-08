#pragma once
#include <wx/bitmap.h>
#include <cstddef>
#include <set>

namespace dewarper::gui {
class BitmapMemory {
  public:
    void add(const wxBitmap &bitmap) {
        if (bitmap.IsOk() && seen_.insert(bitmap.GetRefData()).second)
            bytes_ += std::size_t(bitmap.GetWidth()) * bitmap.GetHeight() * 4;
    }
    std::size_t bytes() const { return bytes_; }

  private:
    std::set<const void *> seen_;
    std::size_t bytes_ = 0;
};
} // namespace dewarper::gui
