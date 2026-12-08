#pragma once

#include "dewarper/page_folds.hpp"
#include "preview_context.hpp"
#include <cmath>

namespace dewarper::gui {
inline constexpr int kPageFoldsViewRevision = 3;

struct FoldShape {
    std::vector<cv::Point2d> line;
    std::vector<std::pair<std::size_t, cv::Point2d>> handles;
};

struct PageFoldsView {
    std::weak_ptr<const Document> document;
    std::size_t page = 0;
    bool failed = false;
    std::vector<std::vector<cv::Point2d>> lines;
    std::vector<std::vector<std::pair<std::size_t, cv::Point2d>>> controls;
    bool automatic = false, resettable = false;
    std::optional<std::size_t> boundary;
    std::size_t own = 0;
};

inline nlohmann::json serializePageFoldsView(const PageFoldsView &view) {
    auto lines = nlohmann::json::array(), controls = nlohmann::json::array();
    for (const auto &line : view.lines) {
        auto points = nlohmann::json::array();
        for (const auto &point : line)
            points.push_back({point.x, point.y});
        lines.push_back(std::move(points));
    }
    for (const auto &handles : view.controls) {
        auto points = nlohmann::json::array();
        for (const auto &[index, point] : handles)
            points.push_back({index, point.x, point.y});
        controls.push_back(std::move(points));
    }
    return {{"algorithm_revision", kPageFoldsViewRevision},
            {"lines", lines},
            {"controls", controls},
            {"automatic", view.automatic},
            {"resettable", view.resettable},
            {"boundary", view.boundary ? nlohmann::json(*view.boundary) : nlohmann::json()},
            {"own", view.own}};
}

inline void restorePageFoldsView(PageFoldsView &view, const nlohmann::json &saved) {
    const auto &lines = saved.at("lines"), &controls = saved.at("controls");
    if (!lines.is_array() || !controls.is_array() || lines.size() != controls.size() ||
        lines.size() > kMaximumPageFolds + 1)
        throw std::runtime_error("invalid cached page folds");
    const auto point = [](const nlohmann::json &value, std::size_t offset) {
        if (!value.is_array() || value.size() != offset + 2)
            throw std::runtime_error("invalid cached page fold point");
        const cv::Point2d result{value.at(offset).get<double>(),
                                 value.at(offset + 1).get<double>()};
        if (!std::isfinite(result.x) || !std::isfinite(result.y))
            throw std::runtime_error("invalid cached page fold point");
        return result;
    };
    PageFoldsView result;
    result.automatic = saved.at("automatic").get<bool>();
    result.resettable = saved.at("resettable").get<bool>();
    if (const auto &boundary = saved.at("boundary"); !boundary.is_null())
        result.boundary = boundary.get<std::size_t>();
    result.own = saved.at("own").get<std::size_t>();
    if (result.own > lines.size() || (result.boundary && *result.boundary >= lines.size()))
        throw std::runtime_error("invalid cached page boundary");
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto &line = lines.at(index), &handles = controls.at(index);
        if (!line.is_array() || !handles.is_array() || line.size() > 2 * kMaximumFoldPoints ||
            handles.size() > kMaximumFoldPoints)
            throw std::runtime_error("invalid cached page fold samples");
        result.lines.emplace_back();
        result.controls.emplace_back();
        for (const auto &value : line)
            result.lines.back().push_back(point(value, 0));
        for (const auto &value : handles) {
            const auto position = point(value, 1);
            const auto handle = value.at(0).get<std::size_t>();
            if (handle >= kMaximumFoldPoints ||
                (!result.controls.back().empty() && handle <= result.controls.back().back().first))
                throw std::runtime_error("invalid cached page fold handle");
            result.controls.back().emplace_back(handle, position);
        }
    }
    result.document = view.document;
    result.page = view.page;
    view = std::move(result);
}

inline std::shared_ptr<const PageFoldsView>
pageFoldsView(const std::shared_ptr<Document> &document, std::size_t page,
              const PipelineCallbacks &callbacks, const std::shared_ptr<PreviewContext> &previews) {
    auto view = std::make_shared<PageFoldsView>();
    view->document = document;
    view->page = page;
    try {
        auto location = previews->location(document, page, {}, {1, 1}, callbacks);
        if (!location.identity.empty()) {
            location = location.withPurpose("page-folds-1");
            if (const auto saved = location.readMetadata()) {
                bool restored = false;
                try {
                    if (saved->value("algorithm_revision", 0) == kPageFoldsViewRevision) {
                        restorePageFoldsView(*view, *saved);
                        restored = true;
                    }
                } catch (const std::exception &) {
                }
                if (callbacks.cancelled && callbacks.cancelled())
                    throw OperationCancelled();
                if (restored)
                    return view;
            }
        }
        const auto shown = shownPageFolds(*document, page, callbacks);
        view->lines = pageFoldLines(*document, page, shown.folds);
        view->controls = pageFoldControlPoints(*document, page, shown.folds);
        view->resettable = pageFoldsResettable(*document, page, callbacks);
        view->automatic = !automaticPageFolds(*document, page, callbacks).empty();
        view->boundary = shown.boundary;
        view->own = shown.own;
        if (!location.identity.empty())
            location.store->writeMetadata(location.identity, serializePageFoldsView(*view));
    } catch (const OperationCancelled &) {
        throw;
    } catch (const std::exception &) {
        return std::make_shared<PageFoldsView>(PageFoldsView{document, page, true});
    }
    return view;
}
} // namespace dewarper::gui
