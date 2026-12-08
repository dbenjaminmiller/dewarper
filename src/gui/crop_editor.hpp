#pragma once

#include <opencv2/core.hpp>
#include <wx/brush.h>
#include <wx/font.h>
#include <wx/graphics.h>
#include <wx/pen.h>
#include <wx/settings.h>
#include <wx/string.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace dewarper::gui {
using CropBounds = std::array<double, 4>;

class CropViewMap {
  public:
    CropViewMap() = default;
    explicit CropViewMap(const std::function<cv::Point2d(cv::Point2d)> &page_at) {
        constexpr double span = 1024;
        origin_ = page_at({0, 0});
        const cv::Point2d across = (page_at({span, 0}) - origin_) / span,
                          down = (page_at({0, span}) - origin_) / span;
        to_page_ = {across.x, down.x, across.y, down.y};
        const double determinant = across.x * down.y - down.x * across.y;
        if (determinant != 0)
            to_view_ = {down.y / determinant, -down.x / determinant, -across.y / determinant,
                        across.x / determinant};
    }
    cv::Point2d view(cv::Point2d page) const { return step(page - origin_); }
    cv::Point2d page(cv::Point2d view) const {
        return origin_ + cv::Point2d(to_page_[0] * view.x + to_page_[1] * view.y,
                                     to_page_[2] * view.x + to_page_[3] * view.y);
    }
    cv::Point2d step(cv::Point2d page) const {
        return {to_view_[0] * page.x + to_view_[1] * page.y,
                to_view_[2] * page.x + to_view_[3] * page.y};
    }
    int pageAxis(int view_axis) const {
        const double x = to_view_[2 * view_axis], y = to_view_[2 * view_axis + 1];
        return std::abs(x) >= std::abs(y) ? 0 : 1;
    }
    bool grows(int view_axis) const { return to_view_[2 * view_axis + pageAxis(view_axis)] > 0; }

  private:
    cv::Point2d origin_;
    std::array<double, 4> to_page_{1, 0, 0, 1}, to_view_{1, 0, 0, 1};
};

class CropEditor {
  public:
    struct Setup {
        CropBounds extent{}, start{};
        double ppu = 1, yppu = 1;
        int margin = 0;
    };
    enum class Part {
        Outside,
        Inside,
        Left,
        Right,
        Top,
        Bottom,
        TopLeft,
        TopRight,
        BottomLeft,
        BottomRight
    };
    struct Modifiers {
        bool keep_shape = false, from_centre = false;
    };
    struct Rect {
        double left = 0, top = 0, right = 0, bottom = 0;
        double width() const { return right - left; }
        double height() const { return bottom - top; }
        bool contains(cv::Point2d point) const {
            return point.x >= left && point.x <= right && point.y >= top && point.y <= bottom;
        }
    };
    static constexpr double kMinimumPixels = 16;
    static constexpr std::size_t kUndoLimit = 100;

    explicit CropEditor(const Setup &setup) {
        adopt(setup);
        box_ = setup_.start;
    }

    void update(Setup setup) {
        cancelDrag();
        setup.start = setup_.start;
        adopt(setup);
        box_ = clamped(box_);
    }
    const Setup &setup() const { return setup_; }
    const CropBounds &box() const { return box_; }
    void restartHere() {
        cancelDrag();
        setup_.start = box_;
    }
    void restartAt(const CropBounds &box) {
        cancelDrag();
        nudging_ = false;
        const auto before = box_;
        auto setup = setup_;
        setup.start = box;
        adopt(setup);
        box_ = setup_.start;
        if (differs(before, box_))
            record(before);
    }
    bool differs(const CropBounds &a, const CropBounds &b) const {
        for (int side = 0; side < 4; ++side)
            if (std::abs(a[side] - b[side]) * (side % 2 ? setup_.yppu : setup_.ppu) >= .5)
                return true;
        return false;
    }
    bool changed() const { return differs(box_, setup_.start); }

    void setBox(const CropBounds &box) { change(clamped(normalized(box))); }
    void reset() { change(clamped(setup_.start)); }
    bool canUndo() const { return !undo_.empty(); }
    bool canRedo() const { return !redo_.empty(); }
    void undo() { step(undo_, redo_); }
    void redo() { step(redo_, undo_); }

    Part partAt(cv::Point2d view, const CropViewMap &map, double reach, double corner) const {
        const auto r = boxRect(map);
        const double rx = std::min(reach, r.width() / 3), ry = std::min(reach, r.height() / 3);
        const double cx = std::min(corner, r.width() / 3), cy = std::min(corner, r.height() / 3);
        if (view.x < r.left - std::max(rx, cx) || view.x > r.right + std::max(rx, cx) ||
            view.y < r.top - std::max(ry, cy) || view.y > r.bottom + std::max(ry, cy))
            return Part::Outside;
        const bool left = view.x - r.left <= r.right - view.x;
        const bool top = view.y - r.top <= r.bottom - view.y;
        const double from_x = left ? std::abs(view.x - r.left) : std::abs(view.x - r.right);
        const double from_y = top ? std::abs(view.y - r.top) : std::abs(view.y - r.bottom);
        if (from_x <= cx && from_y <= cy)
            return top ? (left ? Part::TopLeft : Part::TopRight)
                       : (left ? Part::BottomLeft : Part::BottomRight);
        const bool across = view.x >= r.left && view.x <= r.right,
                   along = view.y >= r.top && view.y <= r.bottom;
        if (from_x <= rx && along)
            return left ? Part::Left : Part::Right;
        if (from_y <= ry && across)
            return top ? Part::Top : Part::Bottom;
        return r.contains(view) ? Part::Inside : Part::Outside;
    }

    void beginDrag(Part part, cv::Point2d page) {
        cancelDrag();
        nudging_ = false;
        drag_ = Drag{part, part == Part::Outside ? clamped(page) : page, box_};
    }
    void dragTo(cv::Point2d page, const CropViewMap &map, Modifiers modifiers) {
        if (!drag_)
            return;
        const auto delta = page - drag_->from;
        if (drag_->part == Part::Inside)
            box_ = moved(drag_->before, delta, map, modifiers.keep_shape);
        else if (drag_->part == Part::Outside)
            box_ = drawn(drag_->from, clamped(page), modifiers);
        else
            box_ = resized(drag_->before, drag_->part, delta, map, modifiers);
    }
    bool endDrag() {
        if (!drag_)
            return false;
        const auto before = drag_->before;
        drag_.reset();
        if (!differs(box_, before)) {
            box_ = before;
            return false;
        }
        record(before);
        return true;
    }
    void cancelDrag() {
        if (drag_)
            box_ = drag_->before;
        drag_.reset();
    }
    std::optional<Part> dragged() const {
        return drag_ ? std::optional<Part>(drag_->part) : std::nullopt;
    }

    bool nudge(cv::Point2d page_step) {
        cancelDrag();
        const auto moved_box = moved(box_, page_step, {}, false);
        if (moved_box == box_)
            return false;
        if (!nudging_)
            record(box_);
        nudging_ = true;
        box_ = moved_box;
        return true;
    }

    Rect viewRect(const CropBounds &bounds, const CropViewMap &map) const {
        const auto a = map.view({bounds[0], bounds[1]}), b = map.view({bounds[2], bounds[3]});
        Rect rect{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
        const auto across = map.step({1 / setup_.ppu, 0}), down = map.step({0, 1 / setup_.yppu});
        rect.right += std::abs(across.x) + std::abs(down.x);
        rect.bottom += std::abs(across.y) + std::abs(down.y);
        return rect;
    }
    Rect boxRect(const CropViewMap &map) const { return viewRect(box_, map); }
    Rect outputRect(const CropViewMap &map) const {
        const double x = setup_.margin / setup_.ppu, y = setup_.margin / setup_.yppu;
        CropBounds output{box_[0] - x, box_[1] - y, box_[2] + x, box_[3] + y};
        if (output[0] > output[2] || output[1] > output[3]) {
            const double middle_x = (box_[0] + box_[2]) / 2, middle_y = (box_[1] + box_[3]) / 2;
            output = {middle_x, middle_y, middle_x, middle_y};
        }
        return viewRect(output, map);
    }
    Rect extentRect(const CropViewMap &map) const { return viewRect(setup_.extent, map); }

    int directions(Part part, const CropViewMap &map) const {
        const auto moving = sides(part, map);
        int result = 0;
        for (int axis = 0; axis < 2; ++axis) {
            if (!moving[axis])
                continue;
            const double lo = box_[axis], hi = box_[axis + 2];
            const double resolution = axis ? setup_.yppu : setup_.ppu;
            if ((hi - lo) * resolution > std::min(kMinimumPixels, extentPixels(axis)) + .5)
                result |= 1;
            if ((moving[axis] > 0 ? setup_.extent[axis + 2] - hi : lo - setup_.extent[axis]) *
                    resolution >
                .5)
                result |= 2;
        }
        return result;
    }

  private:
    struct Drag {
        Part part;
        cv::Point2d from;
        CropBounds before;
    };

    static CropBounds normalized(CropBounds box) {
        if (box[0] > box[2])
            std::swap(box[0], box[2]);
        if (box[1] > box[3])
            std::swap(box[1], box[3]);
        return box;
    }
    void adopt(const Setup &setup) {
        setup_ = setup;
        setup_.start = normalized(setup.start);
        for (int axis = 0; axis < 2; ++axis) {
            setup_.extent[axis] = std::min(setup_.extent[axis], setup_.start[axis]);
            setup_.extent[axis + 2] = std::max(setup_.extent[axis + 2], setup_.start[axis + 2]);
        }
    }
    CropBounds clamped(CropBounds box) const {
        for (int axis = 0; axis < 2; ++axis) {
            const double lo = setup_.extent[axis], hi = setup_.extent[axis + 2];
            const double size = std::min(box[axis + 2] - box[axis], hi - lo);
            box[axis] = std::clamp(box[axis], lo, hi - size);
            box[axis + 2] = box[axis] + size;
        }
        return box;
    }
    cv::Point2d clamped(cv::Point2d point) const {
        return {std::clamp(point.x, setup_.extent[0], setup_.extent[2]),
                std::clamp(point.y, setup_.extent[1], setup_.extent[3])};
    }
    double extentPixels(int axis) const {
        return (setup_.extent[axis + 2] - setup_.extent[axis]) * (axis ? setup_.yppu : setup_.ppu);
    }
    double minimum(int axis, double size) const {
        const double resolution = axis ? setup_.yppu : setup_.ppu;
        return std::min({kMinimumPixels / resolution, size, extentPixels(axis) / resolution});
    }

    void record(const CropBounds &before) {
        undo_.push_back(before);
        if (undo_.size() > kUndoLimit)
            undo_.erase(undo_.begin());
        redo_.clear();
        nudging_ = false;
    }
    void change(const CropBounds &box) {
        cancelDrag();
        if (!differs(box, box_))
            return;
        record(box_);
        box_ = box;
    }
    void step(std::vector<CropBounds> &from, std::vector<CropBounds> &to) {
        cancelDrag();
        nudging_ = false;
        if (from.empty())
            return;
        to.push_back(box_);
        box_ = from.back();
        from.pop_back();
    }

    static std::array<int, 2> sides(Part part, const CropViewMap &map) {
        int across = 0, down = 0;
        switch (part) {
        case Part::Left:
            across = -1;
            break;
        case Part::Right:
            across = 1;
            break;
        case Part::Top:
            down = -1;
            break;
        case Part::Bottom:
            down = 1;
            break;
        case Part::TopLeft:
            across = down = -1;
            break;
        case Part::TopRight:
            across = 1;
            down = -1;
            break;
        case Part::BottomLeft:
            across = -1;
            down = 1;
            break;
        case Part::BottomRight:
            across = down = 1;
            break;
        default:
            break;
        }
        std::array<int, 2> result{0, 0};
        if (across)
            result[map.pageAxis(0)] = map.grows(0) ? across : -across;
        if (down)
            result[map.pageAxis(1)] = map.grows(1) ? down : -down;
        return result;
    }

    CropBounds moved(const CropBounds &box, cv::Point2d delta, const CropViewMap &map,
                     bool one_axis) const {
        if (one_axis) {
            const auto shown = map.step(delta);
            const int still =
                std::abs(shown.x) >= std::abs(shown.y) ? map.pageAxis(1) : map.pageAxis(0);
            (still ? delta.y : delta.x) = 0;
        }
        const auto &extent = setup_.extent;
        const double dx =
            std::clamp(delta.x, std::min(0., extent[0] - box[0]), std::max(0., extent[2] - box[2]));
        const double dy =
            std::clamp(delta.y, std::min(0., extent[1] - box[1]), std::max(0., extent[3] - box[3]));
        return {box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy};
    }

    CropBounds resized(const CropBounds &box, Part part, cv::Point2d delta, const CropViewMap &map,
                       Modifiers modifiers) const {
        const auto moving = sides(part, map);
        const std::array<double, 2> d{delta.x, delta.y};
        std::array<double, 2> lo{box[0], box[1]}, hi{box[2], box[3]};
        const std::array<double, 2> size0{hi[0] - lo[0], hi[1] - lo[1]};
        const bool centre = modifiers.from_centre;
        if (!modifiers.keep_shape) {
            for (int axis = 0; axis < 2; ++axis)
                if (moving[axis])
                    resizeAxis(lo[axis], hi[axis], moving[axis], d[axis], centre, axis,
                               minimum(axis, size0[axis]));
            return {lo[0], lo[1], hi[0], hi[1]};
        }
        std::array<double, 2> factor{1, 1};
        for (int axis = 0; axis < 2; ++axis)
            if (moving[axis] && size0[axis] > 0)
                factor[axis] =
                    (size0[axis] + moving[axis] * d[axis] * (centre ? 2 : 1)) / size0[axis];
        double scale =
            moving[0] && moving[1]
                ? (std::abs(factor[0] - 1) >= std::abs(factor[1] - 1) ? factor[0] : factor[1])
            : moving[0] ? factor[0]
                        : factor[1];
        double smallest = 0, largest = std::numeric_limits<double>::infinity();
        for (int axis = 0; axis < 2; ++axis) {
            if (size0[axis] <= 0)
                continue;
            smallest = std::max(smallest, minimum(axis, size0[axis]) / size0[axis]);
            const double low = setup_.extent[axis], high = setup_.extent[axis + 2];
            const double room = moving[axis] > 0 && !centre ? high - lo[axis]
                                : moving[axis] < 0 && !centre
                                    ? hi[axis] - low
                                    : 2 * std::min((lo[axis] + hi[axis]) / 2 - low,
                                                   high - (lo[axis] + hi[axis]) / 2);
            largest = std::min(largest, room / size0[axis]);
        }
        scale = std::clamp(scale, smallest, std::max(smallest, largest));
        for (int axis = 0; axis < 2; ++axis) {
            const double size = scale * size0[axis];
            if (moving[axis] > 0 && !centre)
                hi[axis] = lo[axis] + size;
            else if (moving[axis] < 0 && !centre)
                lo[axis] = hi[axis] - size;
            else {
                const double middle = (lo[axis] + hi[axis]) / 2;
                lo[axis] = middle - size / 2;
                hi[axis] = middle + size / 2;
            }
        }
        return {lo[0], lo[1], hi[0], hi[1]};
    }
    void resizeAxis(double &lo, double &hi, int side, double d, bool centre, int axis,
                    double least) const {
        const double low = setup_.extent[axis], high = setup_.extent[axis + 2];
        const double lo0 = lo, hi0 = hi;
        if (centre) {
            const double middle = (lo0 + hi0) / 2;
            const double room = std::min(middle - low, high - middle);
            const double half =
                std::clamp((hi0 - lo0) / 2 + side * d, least / 2, std::max(least / 2, room));
            lo = middle - half;
            hi = middle + half;
        } else if (side > 0)
            hi = std::clamp(hi0 + d, lo0 + least, std::max(lo0 + least, high));
        else
            lo = std::clamp(lo0 + d, std::min(low, hi0 - least), hi0 - least);
    }

    CropBounds drawn(cv::Point2d anchor, cv::Point2d to, Modifiers modifiers) const {
        const std::array<double, 2> a{anchor.x, anchor.y}, resolution{setup_.ppu, setup_.yppu};
        std::array<double, 2> p{to.x, to.y};
        std::array<double, 2> lo{}, hi{};
        const auto room = [&](int axis, int direction) {
            const double low = setup_.extent[axis], high = setup_.extent[axis + 2];
            return modifiers.from_centre ? std::min(a[axis] - low, high - a[axis])
                   : direction > 0       ? high - a[axis]
                                         : a[axis] - low;
        };
        if (modifiers.keep_shape) {
            double side = std::max(std::abs(p[0] - a[0]) * resolution[0],
                                   std::abs(p[1] - a[1]) * resolution[1]);
            std::array<int, 2> direction{};
            for (int axis = 0; axis < 2; ++axis) {
                direction[axis] = p[axis] >= a[axis] ? 1 : -1;
                side = std::min(side, room(axis, direction[axis]) * resolution[axis]);
            }
            for (int axis = 0; axis < 2; ++axis)
                p[axis] = a[axis] + direction[axis] * side / resolution[axis];
        }
        for (int axis = 0; axis < 2; ++axis) {
            const double low = setup_.extent[axis], high = setup_.extent[axis + 2];
            const double least = minimum(axis, high - low);
            if (modifiers.from_centre) {
                const double half =
                    std::max(std::min(std::abs(p[axis] - a[axis]), room(axis, 1)), least / 2);
                lo[axis] = std::max(low, a[axis] - half);
                hi[axis] = std::min(high, a[axis] + half);
            } else {
                lo[axis] = std::min(a[axis], p[axis]);
                hi[axis] = std::max(a[axis], p[axis]);
            }
            if (hi[axis] - lo[axis] < least) {
                if (p[axis] >= a[axis]) {
                    hi[axis] = std::min(high, lo[axis] + least);
                    lo[axis] = hi[axis] - least;
                } else {
                    lo[axis] = std::max(low, hi[axis] - least);
                    hi[axis] = lo[axis] + least;
                }
            }
        }
        return {lo[0], lo[1], hi[0], hi[1]};
    }

    Setup setup_;
    CropBounds box_{};
    std::optional<Drag> drag_;
    std::vector<CropBounds> undo_, redo_;
    bool nudging_ = false;
};

inline int cropFramePosition(CropEditor::Part part) {
    using Part = CropEditor::Part;
    switch (part) {
    case Part::Top:
        return 1;
    case Part::Left:
        return 2;
    case Part::Bottom:
        return 4;
    case Part::Right:
        return 8;
    case Part::TopLeft:
        return 1 | 2;
    case Part::TopRight:
        return 1 | 8;
    case Part::BottomLeft:
        return 4 | 2;
    case Part::BottomRight:
        return 4 | 8;
    default:
        return 0;
    }
}

inline void drawCropEditor(wxGraphicsContext &gc, const CropEditor &editor, const CropViewMap &map,
                           const CropEditor::Rect &image, const CropEditor::Rect &visible,
                           double dip, const wxString &size, bool with_handles = true) {
    const auto rounded = [](CropEditor::Rect rect) {
        return CropEditor::Rect{std::round(rect.left), std::round(rect.top), std::round(rect.right),
                                std::round(rect.bottom)};
    };
    const auto box = rounded(editor.boxRect(map)), output = rounded(editor.outputRect(map));
    const auto pixels = [dip](double points) {
        return std::max(1, int(std::lround(points * dip)));
    };
    gc.SetPen(*wxTRANSPARENT_PEN);
    gc.SetBrush(wxBrush(wxColour(0, 0, 0, 128)));
    const double top = std::clamp(output.top, image.top, image.bottom),
                 bottom = std::clamp(output.bottom, image.top, image.bottom),
                 left = std::clamp(output.left, image.left, image.right),
                 right = std::clamp(output.right, image.left, image.right);
    if (top > image.top)
        gc.DrawRectangle(image.left, image.top, image.width(), top - image.top);
    if (bottom < image.bottom)
        gc.DrawRectangle(image.left, bottom, image.width(), image.bottom - bottom);
    if (left > image.left)
        gc.DrawRectangle(image.left, top, left - image.left, bottom - top);
    if (right < image.right)
        gc.DrawRectangle(right, top, image.right - right, bottom - top);
    const wxColour edge(0, 0, 0, 150), line(*wxWHITE);
    const auto stroke = [&](const wxGraphicsPath &path, int width, wxPenStyle style) {
        wxPen dark(edge, width + 2 * pixels(1));
        dark.SetCap(wxCAP_PROJECTING);
        dark.SetJoin(wxJOIN_MITER);
        gc.SetPen(dark);
        gc.StrokePath(path);
        wxPen light(line, width, style);
        light.SetCap(style == wxPENSTYLE_SOLID ? wxCAP_PROJECTING : wxCAP_BUTT);
        light.SetJoin(wxJOIN_MITER);
        gc.SetPen(light);
        gc.StrokePath(path);
    };
    const auto rectangle = [&](const CropEditor::Rect &rect) {
        auto path = gc.CreatePath();
        path.AddRectangle(rect.left, rect.top, rect.width(), rect.height());
        return path;
    };
    const auto inset = [](CropEditor::Rect rect) {
        return CropEditor::Rect{rect.left + .5, rect.top + .5, rect.right - .5, rect.bottom - .5};
    };
    const auto edge_box = inset(box);
    if (editor.setup().margin != 0)
        stroke(rectangle(inset(output)), pixels(1), wxPENSTYLE_SHORT_DASH);
    stroke(rectangle(edge_box), pixels(1), wxPENSTYLE_SOLID);
    if (!with_handles)
        return;
    const int thickness = pixels(3) | 1;
    const double arm = std::min({18. * dip, edge_box.width() / 3, edge_box.height() / 3});
    const double bar_across = std::min(22. * dip, edge_box.width() / 4),
                 bar_down = std::min(22. * dip, edge_box.height() / 4);
    auto handles = gc.CreatePath();
    for (const double x : {edge_box.left, edge_box.right})
        for (const double y : {edge_box.top, edge_box.bottom}) {
            const double toward_x = x == edge_box.left ? arm : -arm,
                         toward_y = y == edge_box.top ? arm : -arm;
            handles.MoveToPoint(x + toward_x, y);
            handles.AddLineToPoint(x, y);
            handles.AddLineToPoint(x, y + toward_y);
        }
    const double middle_x = std::round((box.left + box.right) / 2),
                 middle_y = std::round((box.top + box.bottom) / 2);
    if (edge_box.width() > 2 * arm + bar_across + 4 * thickness)
        for (const double y : {edge_box.top, edge_box.bottom}) {
            handles.MoveToPoint(middle_x - bar_across / 2, y);
            handles.AddLineToPoint(middle_x + bar_across / 2, y);
        }
    if (edge_box.height() > 2 * arm + bar_down + 4 * thickness)
        for (const double x : {edge_box.left, edge_box.right}) {
            handles.MoveToPoint(x, middle_y - bar_down / 2);
            handles.AddLineToPoint(x, middle_y + bar_down / 2);
        }
    stroke(handles, thickness, wxPENSTYLE_SOLID);
    if (size.empty())
        return;
    gc.SetFont(wxSystemSettings::GetFont(wxSYS_DEFAULT_GUI_FONT).Smaller(), *wxWHITE);
    double text_width = 0, text_height = 0;
    gc.GetTextExtent(size, &text_width, &text_height);
    const double padding_x = 7 * dip, padding_y = 3 * dip, gap = 8 * dip;
    const double label_width = text_width + 2 * padding_x,
                 label_height = text_height + 2 * padding_y;
    double x = std::clamp(middle_x - label_width / 2, visible.left + gap,
                          std::max(visible.left + gap, visible.right - gap - label_width));
    double y = box.bottom + gap;
    if (y + label_height > visible.bottom - gap)
        y = std::max(box.top + gap, box.bottom - gap - label_height);
    y = std::clamp(y, visible.top + gap,
                   std::max(visible.top + gap, visible.bottom - gap - label_height));
    gc.SetPen(*wxTRANSPARENT_PEN);
    gc.SetBrush(wxBrush(wxColour(0, 0, 0, 185)));
    gc.DrawRoundedRectangle(x, y, label_width, label_height, 5 * dip);
    gc.DrawText(size, x + padding_x, y + padding_y);
}
} // namespace dewarper::gui
