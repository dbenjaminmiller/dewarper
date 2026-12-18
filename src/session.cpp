#include "pipeline_internal.hpp"
#include "page_boundary.hpp"
#include "parallel.hpp"
#include "source_stamp.hpp"
#include "render_cache.hpp"
#include "dewarper/project_batch.hpp"
#include "dewarper/export_policy.hpp"
#include <zstd.h>
#include <algorithm>
#include <fstream>
#include <optional>
#include <iomanip>
#include <sstream>
#include <limits>
#include <cmath>
#include <map>
#include <set>
#include <array>
#include <streambuf>
#include <condition_variable>
#include <cerrno>

namespace dewarper {
namespace {
using detail::json;
namespace fs = std::filesystem;
json optionalBool(const std::optional<bool> &value) { return value ? json(*value) : json(nullptr); }
json optionalInt(const std::optional<int> &value) { return value ? json(*value) : json(nullptr); }
bool present(const json &object, const char *key) {
    return object.contains(key) && !object.at(key).is_null();
}
std::optional<bool> readBool(const json &value) {
    return value.is_null() ? std::nullopt : std::optional<bool>(value.get<bool>());
}
std::optional<int> readInt(const json &value) {
    return value.is_null() ? std::nullopt : std::optional<int>(value.get<int>());
}
cv::Point2d readPoint(const json &value) {
    if (!value.is_array() || value.size() != 2)
        throw Error("invalid session point");
    cv::Point2d point(value.at(0).get<double>(), value.at(1).get<double>());
    if (!detail::finite(point))
        throw Error("nonfinite session point");
    return point;
}
std::vector<cv::Point2d> readPoints(const json &value) {
    if (!value.is_array() || value.size() > 100000)
        throw Error("invalid session observation array");
    std::vector<cv::Point2d> points;
    for (const auto &point : value)
        points.push_back(readPoint(point));
    return points;
}
json foldsJson(const std::vector<BoundingFold> &folds) {
    json saved = json::array();
    for (const auto &bound : folds) {
        json entry = {{"points", detail::points(bound.fold.points)},
                      {"page_side", bound.page_side}};
        if (!bound.fold.editable_points.empty())
            entry["editable_points"] = bound.fold.editable_points;
        saved.push_back(std::move(entry));
    }
    return saved;
}
std::vector<BoundingFold> readFolds(const json &value) {
    if (!value.is_array())
        throw Error("invalid session page folds");
    std::vector<BoundingFold> folds;
    for (const auto &saved : value) {
        BoundingFold bound;
        bound.fold.points = readPoints(saved.at("points"));
        bound.fold.editable_points = saved.value("editable_points", std::vector<std::size_t>{});
        bound.fold.vertical = saved.value("vertical", true);
        bound.fold.support = 1.;
        bound.fold.diagnostics = {{"user", true}};
        bound.page_side = saved.at("page_side").get<int>();
        bound.diagnostics = {{"user", true}};
        folds.push_back(std::move(bound));
    }
    return folds;
}
} // namespace

namespace {
constexpr std::uint64_t fnv_offset_basis = 14695981039346656037ULL;
std::uint64_t fnv1a(std::uint64_t hash, const unsigned char *bytes, std::size_t count) {
    constexpr std::uint64_t fnv_prime = 1099511628211ULL;
    for (std::size_t i = 0; i < count; ++i) {
        hash ^= bytes[i];
        hash *= fnv_prime;
    }
    return hash;
}
std::uint64_t fnv1a(std::uint64_t hash, std::uint64_t value) {
    std::array<unsigned char, 8> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    return fnv1a(hash, bytes.data(), bytes.size());
}
std::string hexDigits(std::uint64_t hash) {
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}
} // namespace

std::string detail::fileFingerprint(const fs::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw Error("cannot read session source image");
    std::uint64_t hash = fnv_offset_basis;
    char block[65536];
    while (stream) {
        stream.read(block, sizeof(block));
        hash = fnv1a(hash, reinterpret_cast<const unsigned char *>(block),
                     static_cast<std::size_t>(stream.gcount()));
    }
    if (stream.bad())
        throw Error("cannot read session source image");
    return hexDigits(hash);
}

std::string detail::contentFingerprint(const cv::Mat &pixels) {
    if (pixels.type() != CV_8UC3)
        throw std::invalid_argument("content fingerprints are of 8-bit BGR pixels");
    constexpr int band_rows = 64;
    const int bands = (pixels.rows + band_rows - 1) / band_rows;
    const auto row_bytes = static_cast<std::size_t>(pixels.cols) * pixels.elemSize();
    std::vector<std::uint64_t> hashes(static_cast<std::size_t>(bands));
    detail::parallelChunks(bands, 1, [&](int begin, int end) {
        for (int band = begin; band < end; ++band) {
            std::uint64_t hash = fnv_offset_basis;
            for (int y = band * band_rows; y < std::min(pixels.rows, (band + 1) * band_rows); ++y)
                hash = fnv1a(hash, pixels.ptr(y), row_bytes);
            hashes[static_cast<std::size_t>(band)] = hash;
        }
    });
    auto hash = fnv1a(fnv1a(fnv_offset_basis, static_cast<std::uint64_t>(pixels.cols)),
                      static_cast<std::uint64_t>(pixels.rows));
    for (const auto band : hashes)
        hash = fnv1a(hash, band);
    return hexDigits(hash);
}

std::string detail::cachedFileFingerprint(const fs::path &path) {
    struct Entry {
        detail::SourceStamp stamp;
        std::string hash;
        bool complete = false;
        std::exception_ptr failure;
        std::condition_variable ready;
    };
    static std::mutex mutex;
    static std::map<fs::path, std::shared_ptr<Entry>> cache;
    const auto canonical = fs::weakly_canonical(path);
    const auto stamp = sourceStamp(canonical);
    std::shared_ptr<Entry> entry;
    {
        std::unique_lock<std::mutex> lock(mutex);
        auto &slot = cache[canonical];
        if (slot && slot->stamp == stamp) {
            entry = slot;
            entry->ready.wait(lock, [&] { return entry->complete; });
            if (entry->failure)
                std::rethrow_exception(entry->failure);
            return entry->hash;
        }
        entry = std::make_shared<Entry>();
        entry->stamp = stamp;
        slot = entry;
    }
    std::string hash;
    std::exception_ptr failure;
    try {
        hash = fileFingerprint(canonical);
        if (sourceStamp(canonical) != stamp)
            throw SourceChanged(Message("source image changed while it was being read"));
    } catch (...) {
        failure = std::current_exception();
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        entry->hash = std::move(hash);
        entry->failure = failure;
        entry->complete = true;
        if (failure && cache[canonical] == entry)
            cache.erase(canonical);
    }
    entry->ready.notify_all();
    if (failure)
        std::rethrow_exception(failure);
    return entry->hash;
}

namespace {
class FingerprintCache {
    struct Read {
        detail::SourceStamp stamp;
        std::string hash;
    };
    std::map<fs::path, Read> reads_;
    std::mutex mutex_;

  public:
    std::string get(const fs::path &path) {
        const auto canonical = fs::weakly_canonical(path);
        const auto read = detail::readSteadily([&] {
            const auto before = detail::sourceStamp(canonical);
            auto hash = detail::cachedFileFingerprint(canonical);
            if (detail::sourceStamp(canonical) != before)
                throw SourceChanged(Message("source image changed while it was being read"));
            return Read{before, std::move(hash)};
        });
        std::lock_guard<std::mutex> lock(mutex_);
        reads_.emplace(canonical, read);
        return read.hash;
    }
    void verifyUnchanged() const {
        for (const auto &file : reads_)
            if (detail::sourceStamp(file.first) != file.second.stamp &&
                detail::readSteadily([&] { return detail::cachedFileFingerprint(file.first); }) !=
                    file.second.hash)
                throw Error("source image changed while saving or opening the project");
    }
};
json matrixJson(const cv::Mat &matrix) {
    json rows = json::array();
    for (int y = 0; y < matrix.rows; ++y) {
        json row = json::array();
        for (int x = 0; x < matrix.cols; ++x) {
            if (matrix.channels() == 1)
                row.push_back(matrix.at<double>(y, x));
            else {
                const auto offset = matrix.at<cv::Vec2d>(y, x);
                row.push_back({offset[0], offset[1]});
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}
constexpr int kMaximumMeshSide = 256;

cv::Mat readMatrix(const json &value, int channels) {
    if (!value.is_array() || value.size() > static_cast<std::size_t>(kMaximumMeshSide))
        throw Error("invalid session mesh");
    if (value.empty())
        return {};
    const int height = static_cast<int>(value.size()), width = static_cast<int>(value.at(0).size());
    if (height < 2 || width < 2 || width > kMaximumMeshSide)
        throw Error("invalid session mesh size");
    cv::Mat result(height, width, channels == 1 ? CV_64F : CV_64FC2);
    for (int y = 0; y < height; ++y) {
        if (value.at(y).size() != static_cast<std::size_t>(width))
            throw Error("session mesh rows differ in length");
        for (int x = 0; x < width; ++x) {
            if (channels == 1) {
                const double height = value.at(y).at(x).get<double>();
                if (!std::isfinite(height))
                    throw Error("nonfinite session mesh");
                result.at<double>(y, x) = height;
            } else {
                const auto offset = readPoint(value.at(y).at(x));
                result.at<cv::Vec2d>(y, x) = {offset.x, offset.y};
            }
        }
    }
    return result;
}
json modelJson(const PageModel &model) {
    json rotation = json::array();
    for (double value : model.rotation.val)
        rotation.push_back(value);
    return {{"rotation", rotation},
            {"translation", {model.translation[0], model.translation[1], model.translation[2]}},
            {"focal", model.focal},
            {"principal", detail::point(model.principal)},
            {"curvature", model.curvature},
            {"skew", model.skew},
            {"pixel_scale", model.pixel_scale},
            {"sampling_floor", model.sampling_floor},
            {"bend_rate", model.bend_rate},
            {"radial", model.radial},
            {"aspect", model.aspect},
            {"camera_skew", model.camera_skew},
            {"twist", model.twist},
            {"taper", model.taper},
            {"axis_tilt", model.axis_tilt},
            {"height_scale", model.height_scale},
            {"music_bounds", model.music_bounds},
            {"height_grid", matrixJson(model.height_grid)},
            {"offset_grid", matrixJson(model.offset_grid)},
            {"height_bounds", model.height_bounds ? json(*model.height_bounds) : json(nullptr)},
            {"diagnostics", model.diagnostics}};
}
std::array<double, 4> readBounds(const json &value) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    std::array<double, 4> bounds{nan, nan, nan, nan};
    const auto found = value.find("music_bounds");
    if (found == value.end() || !found->is_array() || found->size() != bounds.size())
        return bounds;
    for (std::size_t i = 0; i < bounds.size(); ++i)
        if (found->at(i).is_number())
            bounds[i] = found->at(i).get<double>();
    return bounds;
}
PageModel readModel(const json &value) {
    PageModel model;
    const auto rotation = value.at("rotation").get<std::array<double, 9>>();
    std::copy(rotation.begin(), rotation.end(), model.rotation.val);
    const auto translation = value.at("translation").get<std::array<double, 3>>();
    model.translation = {translation[0], translation[1], translation[2]};
    model.principal = readPoint(value.at("principal"));
    const std::pair<const char *, double *> parameters[] = {
        {"focal", &model.focal},         {"curvature", &model.curvature},
        {"skew", &model.skew},           {"pixel_scale", &model.pixel_scale},
        {"bend_rate", &model.bend_rate}, {"radial", &model.radial},
        {"aspect", &model.aspect},       {"camera_skew", &model.camera_skew},
        {"twist", &model.twist},         {"taper", &model.taper},
        {"axis_tilt", &model.axis_tilt}};
    for (const auto &[name, target] : parameters) {
        *target = value.at(name).get<double>();
        if (!std::isfinite(*target))
            throw Error("nonfinite session geometry");
    }
    model.height_scale = value.value("height_scale", 1.);
    model.sampling_floor = value.value("sampling_floor", 0.);
    if (!std::isfinite(model.sampling_floor) || model.sampling_floor < 0.)
        throw Error("invalid session sampling scale");
    if (model.focal <= 0 || model.pixel_scale <= 0 || !(model.height_scale > 0) ||
        !std::isfinite(model.height_scale))
        throw Error("invalid session geometry scale");
    model.music_bounds = readBounds(value);
    model.height_grid = readMatrix(value.at("height_grid"), 1);
    model.offset_grid = readMatrix(value.at("offset_grid"), 2);
    if (!value.at("height_bounds").is_null())
        model.height_bounds = value.at("height_bounds").get<std::array<double, 4>>();
    if (!model.height_grid.empty() &&
        (!model.height_bounds || model.height_grid.size() != model.offset_grid.size()))
        throw Error("inconsistent session mesh");
    model.diagnostics = value.at("diagnostics");
    model.rebuild();
    return model;
}
json staffJson(const StaffTrace &staff) {
    return {{"x", staff.x},
            {"y", staff.y},
            {"confidence", staff.confidence},
            {"left", staff.left ? detail::point(*staff.left) : json(nullptr)},
            {"right", staff.right ? detail::point(*staff.right) : json(nullptr)}};
}
json stavesJson(const std::vector<StaffTrace> &staves) {
    json saved = json::array();
    for (const auto &staff : staves)
        saved.push_back(staffJson(staff));
    return saved;
}
StaffTrace readStaff(const json &value) {
    StaffTrace staff;
    staff.x = value.at("x").get<std::vector<double>>();
    for (const auto &row : value.at("y")) {
        if (row.size() != 5)
            throw Error("invalid session staff observation");
        std::array<double, 5> coordinates;
        for (int i = 0; i < 5; ++i)
            coordinates[i] = row.at(i).is_null() ? std::numeric_limits<double>::quiet_NaN()
                                                 : row.at(i).get<double>();
        staff.y.push_back(coordinates);
    }
    if (staff.x.size() != staff.y.size())
        throw Error("inconsistent session staff observations");
    staff.confidence = value.at("confidence").get<double>();
    if (!value.at("left").is_null())
        staff.left = readPoint(value.at("left"));
    if (!value.at("right").is_null())
        staff.right = readPoint(value.at("right"));
    return staff;
}
DocumentEvidence readEvidence(const json &value) {
    DocumentEvidence evidence;
    evidence.reference_boundary = value.at("reference_boundary").get<std::string>();
    for (const auto &row : value.at("text_baselines"))
        evidence.text_baselines.push_back(readPoints(row));
    for (const auto &[name, line] : value.at("page_edges").items())
        evidence.page_edges[name] = readPoints(line);
    for (const auto &[name, line] : value.at("physical_page_edges").items())
        evidence.physical_page_edges[name] = readPoints(line);
    for (const auto &line : value.at("reference_lines"))
        evidence.reference_lines.push_back({line.at("name").get<std::string>(),
                                            line.at("orientation").get<int>(),
                                            readPoints(line.at("points"))});
    return evidence;
}
void readObservations(const json &saved, PageResult &page) {
    for (const auto &staff : saved.at("staves"))
        page.staves.push_back(readStaff(staff));
    if (!saved.at("evidence").is_null())
        page.evidence = readEvidence(saved.at("evidence"));
}
json controlsJson(const std::vector<ControlPoint> &controls) {
    json saved = json::array();
    for (const auto &control : controls) {
        json entry = {{"id", control.id},
                      {"anchor", detail::point(control.anchor)},
                      {"position", detail::point(control.position)},
                      {"edited", control.edited},
                      {"music_corner", control.music_corner},
                      {"guide_id", control.guide_id},
                      {"guide_axis", control.guide_axis},
                      {"rectangle_side", control.rectangle_side}};
        if (control.marker)
            entry["marker"] = true;
        if (control.local)
            entry["local"] = true;
        saved.push_back(std::move(entry));
    }
    return saved;
}
bool automaticHandles(const json &saved, const std::vector<ControlPoint> &controls) {
    if (controls.empty() ||
        std::any_of(controls.begin(), controls.end(), [](const ControlPoint &control) {
            return control.edited || control.marker || control.local;
        }))
        return false;
    PageResult page;
    page.model = readModel(saved.at("model"));
    readObservations(saved, page);
    const auto automatic = detail::initialControls(page);
    return std::equal(controls.begin(), controls.end(), automatic.begin(), automatic.end(),
                      [](const ControlPoint &a, const ControlPoint &b) {
                          return a.id == b.id && a.anchor == b.anchor && a.position == b.position &&
                                 a.edited == b.edited && a.music_corner == b.music_corner &&
                                 a.guide_id == b.guide_id && a.guide_axis == b.guide_axis &&
                                 a.rectangle_side == b.rectangle_side && a.marker == b.marker &&
                                 a.local == b.local;
                      });
}
json renderData(const RenderOptions &options) {
    return {{"width", optionalInt(options.width)},
            {"height", options.height},
            {"scale", options.scale},
            {"crop", options.crop},
            {"extra_crop_margin", options.extra_crop_margin},
            {"crop_background", options.crop_background},
            {"quarter_turns", options.quarter_turns},
            {"diagnostic", options.diagnostic}};
}
RenderOptions readRenderData(const json &data, const RenderOptions &defaults) {
    RenderOptions options;
    options.width = data.contains("width") ? readInt(data.at("width")) : defaults.width;
    options.height = data.value("height", defaults.height);
    options.scale = data.value("scale", defaults.scale);
    options.crop = savedCrop(data.value("crop", defaults.crop));
    options.diagnostic = data.value("diagnostic", defaults.diagnostic);
    options.extra_crop_margin = data.value("extra_crop_margin", defaults.extra_crop_margin);
    options.quarter_turns = data.value("quarter_turns", defaults.quarter_turns);
    options.crop_background = data.value("crop_background", defaults.crop_background);
    if ((options.width && *options.width < 8) || !std::isfinite(options.height) ||
        options.height <= 0 || !std::isfinite(options.scale) || options.scale <= 0 ||
        !validCropBackground(options.crop_background) || !validCrop(options.crop))
        throw Error("invalid saved page rendering settings");
    return options;
}
json analysisData(const AnalysisOptions &options) {
    json data = {{"page_count", optionalInt(options.page_count)},
                 {"music", optionalBool(options.music)},
                 {"crinkled", optionalBool(options.crinkled)},
                 {"analysis_size", options.analysis_size},
                 {"orientation", orientationChoice(options)},
                 {"correction", correctionName(options.correction)}};
    if (options.boundary)
        data["page_boundary"] = detail::boundaryJson(*options.boundary);
    return data;
}
Correction savedCorrection(const json &data, Correction fallback, bool strict = true) {
    if (data.contains("correction")) {
        const auto &value = data.at("correction");
        const auto named =
            value.is_string() ? namedCorrection(value.get<std::string>()) : std::nullopt;
        if (named)
            return *named;
        if (strict)
            throw Error("invalid saved correction type");
        return fallback;
    }
    if (data.contains("auto_correction")) {
        const auto &value = data.at("auto_correction");
        if (strict || value.is_boolean())
            return value.get<bool>() ? Correction::Full : Correction::None;
        return fallback;
    }
    return data.contains("music") ? Correction::Full : fallback;
}
AnalysisOptions readAnalysisData(const json &data, const AnalysisOptions &defaults) {
    AnalysisOptions options;
    options.page_count =
        data.contains("page_count") ? readInt(data.at("page_count")) : defaults.page_count;
    options.music = data.contains("music") ? readBool(data.at("music")) : defaults.music;
    options.correction = savedCorrection(data, defaults.correction);
    options.crinkled =
        data.contains("crinkled") ? readBool(data.at("crinkled")) : defaults.crinkled;
    options.analysis_size = data.value("analysis_size", defaults.analysis_size);
    setOrientationChoice(options, detail::savedOrientation(data, orientationChoice(defaults)));
    if (data.contains("page_boundary"))
        options.boundary = detail::boundaryFromJson(data.at("page_boundary"));
    if ((options.page_count && *options.page_count != 1 && *options.page_count != 2) ||
        (options.boundary && options.page_count != 2) || options.analysis_size < 512)
        throw Error("invalid saved page analysis settings");
    return options;
}

json savedLocation(const fs::path &absolute, const fs::path &project_path) {
    std::error_code error;
    const auto relative = fs::relative(absolute, fs::absolute(project_path).parent_path(), error);
    return {{"absolute_path", absolute.generic_u8string()},
            {"relative_path",
             error || relative.empty() ? json(nullptr) : json(relative.generic_u8string())}};
}

constexpr int kSavedVersion = 7;

json sessionData(const std::filesystem::path &path, const Document &document,
                 const RenderOptions &render, FingerprintCache &fingerprints) {
    if (sameFile(path, document.source_path))
        throw Error("session file must not overwrite the source image");
    const auto absolute = fs::absolute(document.source_path);
    json pages = json::array();
    for (const auto &page : document.pages) {
        json keystone = nullptr;
        if (page.keystone) {
            keystone = json::array();
            for (const auto &corner : *page.keystone)
                keystone.push_back(detail::point(corner));
        }
        json saved = {{"model", modelJson(page.model)},
                      {"automatic_model",
                       page.automatic_model ? modelJson(*page.automatic_model) : json(nullptr)},
                      {"staves", stavesJson(page.staves)},
                      {"keystone", keystone},
                      {"placed_corners", page.placed_corners},
                      {"evidence", page.evidence ? page.evidence->toJson() : json(nullptr)},
                      {"custom_crop", page.custom_crop ? json(*page.custom_crop) : json(nullptr)},
                      {"custom_crop_active", page.custom_crop_active}};
        if (automaticHandles(saved, page.controls))
            saved["automatic_controls"] = true;
        else
            saved["controls"] = controlsJson(page.controls);
        if (page.folds)
            saved["folds"] = foldsJson(*page.folds);
        if (page.seen_by_facing) {
            const auto &seen = *page.seen_by_facing;
            saved["seen_by_facing"] = {
                {"model", modelJson(seen.model)},
                {"staves", stavesJson(seen.staves)},
                {"evidence", seen.evidence ? seen.evidence->toJson() : json(nullptr)}};
        }
        pages.push_back(std::move(saved));
    }
    auto analysis = analysisData(document.options);
    analysis["analysis_scale"] = document.analysis_scale;
    std::optional<detail::SourceFingerprints> known;
    std::string source_fingerprint;
    try {
        known = detail::sourceFingerprints(document);
        source_fingerprint = known ? known->bytes : fingerprints.get(absolute);
    } catch (const fs::filesystem_error &) {
        const auto check = checkSource(document.source_path);
        const auto name = document.source_path.filename().u8string();
        if (check.state == SourceCheck::State::Missing)
            throw Error("The source file “%s” can no longer be found.", name);
        if (check.state == SourceCheck::State::Unexaminable)
            throw Error("The source file “%s” could not be examined (%s).", name,
                        examinationReason(check.error));
        throw;
    }
    const auto source_size = sourceSize(document);
    auto source = savedLocation(absolute, path);
    source.update({{"fingerprint_algorithm", "fnv1a64"},
                   {"fingerprint", source_fingerprint},
                   {"frame", document.source_frame},
                   {"frame_count", document.source_frame_count},
                   {"listed_frames", document.source_listed_frames},
                   {"quarter_turns", document.image.automatic_quarter_turns},
                   {"size", {source_size.width, source_size.height}}});
    if (document.image.script != TextScript::Latin)
        source["script"] = scriptName(document.image.script);
    if (known && !known->content.empty())
        source.update({{"content_fingerprint_algorithm", detail::content_fingerprint_algorithm},
                       {"content_fingerprint", known->content}});
    if (known && !known->verified.empty())
        source["verified_fingerprint"] = known->verified;
    json session = {{"format", "dewarper-session"},
                    {"version", kSavedVersion},
                    {"source", std::move(source)},
                    {"analysis", analysis},
                    {"render", renderData(render)},
                    {"assessment", document.assessment},
                    {"pages", nullptr}};
    session["pages"] = std::move(pages);
    return session;
}
void requireReadableVersion(const json &saved, const char *format) {
    const int version = saved.value("version", 0);
    const bool project = std::string(format) == "dewarper-project";
    if (saved.value("format", "") != format)
        throw InvalidProject(project ? Message("not a Dewarper project file")
                                     : Message("not a Dewarper session file"));
    if (version > kSavedVersion) {
        const auto saved_with = saved.value("last_saved_with", std::string());
        if (saved_with.empty())
            throw NewerProject(
                project ? Message("this project was saved by a later release of Dewarper, which "
                                  "this release cannot open")
                        : Message("this session was saved by a later release of Dewarper, which "
                                  "this release cannot open"),
                saved_with);
        throw NewerProject(
            project
                ? Message("this project was saved by a later release of Dewarper (%s), which this "
                          "release cannot open",
                          saved_with)
                : Message("this session was saved by a later release of Dewarper (%s), which this "
                          "release cannot open",
                          saved_with),
            saved_with);
    }
    if (version < 1)
        throw InvalidProject(project ? Message("unsupported Dewarper project format or version")
                                     : Message("unsupported Dewarper session format or version"));
}

bool customBeforeBothCrops(const json &page) {
    return !page.contains("custom_crop_active") && present(page, "custom_crop");
}

fs::path resolveSavedSource(const json &source, const fs::path &project_path) {
    if (source.contains("relative_path") && source.at("relative_path").is_string()) {
        const auto relative = fs::u8path(source.at("relative_path").get<std::string>());
        const auto candidate = fs::absolute(project_path).parent_path() / relative;
        std::error_code error;
        if (!relative.empty() && fs::is_regular_file(candidate, error))
            return comparablePath(candidate);
    }
    return comparablePath(fs::u8path(source.at("absolute_path").get<std::string>()));
}

bool usableBounds(const std::array<double, 4> &bounds, const PageModel &model, cv::Size size) {
    if (!std::all_of(bounds.begin(), bounds.end(),
                     [](double value) { return std::isfinite(value); }) ||
        !(bounds[2] > bounds[0]) || !(bounds[3] > bounds[1]))
        return false;
    constexpr double infinity = std::numeric_limits<double>::infinity();
    cv::Point2d low(infinity, infinity), high(-infinity, -infinity);
    for (const auto &corner : model.forward(std::vector<cv::Point2d>{{bounds[0], bounds[1]},
                                                                     {bounds[2], bounds[1]},
                                                                     {bounds[2], bounds[3]},
                                                                     {bounds[0], bounds[3]}})) {
        if (!detail::finite(corner))
            return false;
        low = {std::min(low.x, corner.x), std::min(low.y, corner.y)};
        high = {std::max(high.x, corner.x), std::max(high.y, corner.y)};
    }
    return high.x >= 0 && high.y >= 0 && low.x <= size.width - 1. && low.y <= size.height - 1.;
}
std::array<double, 4> spanned(const std::vector<cv::Point2d> &points) {
    constexpr double infinity = std::numeric_limits<double>::infinity();
    std::array<double, 4> bounds{infinity, infinity, -infinity, -infinity};
    for (const auto &point : points)
        if (detail::finite(point))
            bounds = {std::min(bounds[0], point.x), std::min(bounds[1], point.y),
                      std::max(bounds[2], point.x), std::max(bounds[3], point.y)};
    return bounds;
}
std::vector<cv::Point2d> observations(const PageResult &page) {
    std::vector<cv::Point2d> points;
    for (const auto &staff : page.staves) {
        for (std::size_t i = 0; i < staff.x.size() && i < staff.y.size(); ++i)
            for (const double y : staff.y[i])
                if (std::isfinite(y))
                    points.emplace_back(staff.x[i], y);
        for (const auto &end : {staff.left, staff.right})
            if (end)
                points.push_back(*end);
    }
    if (page.evidence) {
        const auto &evidence = *page.evidence;
        for (const auto &row : evidence.text_baselines)
            points.insert(points.end(), row.begin(), row.end());
        for (const auto *edges : {&evidence.page_edges, &evidence.physical_page_edges})
            for (const auto &[name, line] : *edges)
                points.insert(points.end(), line.begin(), line.end());
        for (const auto &line : evidence.reference_lines)
            points.insert(points.end(), line.points.begin(), line.points.end());
    }
    return points;
}
std::vector<cv::Point2d> photographBorder(cv::Size size) {
    std::vector<cv::Point2d> points;
    const double right = size.width - 1., bottom = size.height - 1.;
    for (int i = 0; i <= 32; ++i) {
        const double x = right * i / 32., y = bottom * i / 32.;
        points.insert(points.end(), {{x, 0.}, {x, bottom}, {0., y}, {right, y}});
    }
    return points;
}
std::optional<std::array<double, 4>> defaultBounds(const PageModel &model, const PageResult &page,
                                                   cv::Size size) {
    std::vector<std::array<double, 4>> candidates{readBounds(model.diagnostics)};
    const auto observed = observations(page);
    if (!observed.empty())
        candidates.push_back(spanned(model.inverse(observed)));
    candidates.push_back(spanned(model.inverse(photographBorder(size))));
    for (const auto &bounds : candidates)
        if (usableBounds(bounds, model, size))
            return bounds;
    return std::nullopt;
}
bool restoreBounds(PageModel &model, const PageResult &page, cv::Size size) {
    if (usableBounds(model.music_bounds, model, size))
        return false;
    const auto bounds = defaultBounds(model, page, size);
    if (bounds)
        model.music_bounds = *bounds;
    return bounds.has_value();
}
bool clearDamagedRole(ControlPoint &control) {
    const bool damaged = control.music_corner < -1 || control.music_corner > 3 ||
                         control.guide_axis < -1 || control.guide_axis > 1 ||
                         control.rectangle_side < -1 || control.rectangle_side > 3;
    if (damaged)
        control.music_corner = control.guide_id = control.guide_axis = control.rectangle_side = -1;
    return damaged;
}
bool readPageFolds(Document &document, std::size_t page, const json &saved, cv::Size size) {
    try {
        auto folds = readFolds(saved);
        const double reach = 4. * std::max(size.width, size.height);
        const cv::Point2d middle(size.width * .5, size.height * .5);
        for (const auto &bound : folds)
            for (const auto &point : bound.fold.points)
                if (!(std::abs(point.x - middle.x) <= reach &&
                      std::abs(point.y - middle.y) <= reach))
                    return false;
        setPageFolds(document, page, std::move(folds));
        return true;
    } catch (const Error &) {
    } catch (const json::exception &) {
    } catch (const std::invalid_argument &) {
    }
    return false;
}

Document documentFromSession(const json &session, const std::filesystem::path &path,
                             RenderOptions *render, const PipelineCallbacks &callbacks,
                             FingerprintCache &fingerprints, const SettingDefaults &defaults,
                             std::vector<Message> &warnings, const Document *decoded = nullptr,
                             bool lazy = false, bool geometry_validated = false,
                             bool defer_geometry = false) {
    detail::checkCancelled(callbacks);
    requireReadableVersion(session, "dewarper-session");
    const auto &source = session.at("source");
    const auto source_path = resolveSavedSource(source, path);
    detail::SourceFingerprints saved_fingerprints{
        source.value("fingerprint", std::string()),
        {},
        source.value("verified_fingerprint", std::string())};
    if (source.value("content_fingerprint_algorithm", "") == detail::content_fingerprint_algorithm)
        saved_fingerprints.content = source.value("content_fingerprint", std::string());
    if (source.value("fingerprint_algorithm", "") != "fnv1a64")
        throw Error("the session source image has changed; reopen the image for a new analysis");
    const auto file_bytes = lazy ? std::string() : fingerprints.get(source_path);
    Document document;
    document.validate_geometry_on_use = defer_geometry && !geometry_validated;
    document.source_path = source_path;
    document.source_frame = source.value("frame", std::size_t(0));
    if (decoded && (document.source_path != comparablePath(decoded->source_path) ||
                    document.source_frame != decoded->source_frame))
        throw Error("cached page modes must reference the same source image frame");
    const int quarter_turns = source.value("quarter_turns", 0);
    if (quarter_turns < -1 || quarter_turns > 2)
        throw Error("invalid saved source quarter turns");
    if (decoded && decoded->image.automatic_quarter_turns != quarter_turns)
        throw Error("cached page modes must share the same source orientation");
    const auto script = namedScript(source.value("script", std::string("latin")));
    if (!script)
        throw Error("invalid saved source script");
    const auto saved_size = source.at("size").get<std::array<int, 2>>();
    const cv::Size size(saved_size[0], saved_size[1]);
    const auto &analysis = session.at("analysis");
    document.options = readAnalysisData(analysis, defaults.analysis);
    if (lazy) {
        if (size.width < 1 || size.height < 1)
            throw Error("invalid saved source image size");
        document.image.automatic_quarter_turns = quarter_turns;
        document.image.script = *script;
        const std::optional<std::size_t> frame_count =
            source.contains("frame_count")
                ? std::optional<std::size_t>(source.at("frame_count").get<std::size_t>())
                : std::nullopt;
        document.source_frame_count = frame_count.value_or(document.source_frame + 1);
        document.analysis_scale = detail::analysisScale(size, document.options.analysis_size);
        if (decoded && decoded->pixel_store && decoded->analysis_scale == document.analysis_scale)
            document.pixel_store = decoded->pixel_store;
        else
            document.pixel_store = detail::lazyPixelStore(
                {document.source_path, document.source_frame, quarter_turns, size,
                 document.analysis_scale, saved_fingerprints, frame_count, *script});
    } else {
        document.image = decoded ? sourceImage(*decoded)
                                 : readImage(source_path, document.source_frame, quarter_turns);
        document.image.script = *script;
        document.source_frame_count = document.image.source_frame_count;
        if (source.contains("frame_count") &&
            source.at("frame_count").get<std::size_t>() != document.source_frame_count)
            throw Error("the session source image frame count has changed");
        if (document.image.bgr.size() != size)
            throw Error("the session source image dimensions have changed");
        auto content = detail::contentFingerprint(document.image.bgr);
        if (saved_fingerprints.content.empty() && !saved_fingerprints.known(file_bytes))
            saved_fingerprints = {file_bytes, {}, {}};
        else if (!saved_fingerprints.known(file_bytes)) {
            if (content != saved_fingerprints.content)
                throw Error(
                    "the session source image has changed; reopen the image for a new analysis");
            saved_fingerprints.verified = file_bytes;
        }
        saved_fingerprints.content = std::move(content);
        if (!decoded) {
            const auto &identity = *document.image.source_identity;
            std::lock_guard<std::mutex> lock(identity.mutex);
            identity.fingerprint = saved_fingerprints.bytes;
            identity.content = saved_fingerprints.content;
            identity.verified = saved_fingerprints.verified;
        }
        if (decoded && decoded->options.analysis_size == document.options.analysis_size) {
            document.analysis_bgr = analysisPixels(*decoded);
            document.gray = grayPixels(*decoded);
            document.analysis_scale = decoded->analysis_scale;
        } else
            detail::prepareAnalysis(document);
    }
    if (document.analysis_scale != analysis.at("analysis_scale").get<double>())
        throw Error("session analysis coordinates do not match the source image");
    document.source_listed_frames = source.value("listed_frames", std::size_t{0});
    document.assessment = session.at("assessment");
    const auto &pages = session.at("pages");
    if (!pages.is_array() || pages.empty() || pages.size() > 2)
        throw Error("a session must contain one or two pages");
    if (const auto &boundary = document.options.boundary)
        if (boundary->points.empty() || pages.size() != 2)
            throw Error("a page boundary must divide two pages");
    const auto analysis_size = analysisSize(document);
    bool restored = false;
    for (const auto &saved : pages) {
        PageResult page;
        page.model = readModel(saved.at("model"));
        if (present(saved, "automatic_model"))
            page.automatic_model = readModel(saved.at("automatic_model"));
        readObservations(saved, page);
        restored = restoreBounds(page.model, page, analysis_size) || restored;
        if (page.automatic_model)
            restored = restoreBounds(*page.automatic_model, page, analysis_size) || restored;
        const bool automatic = !saved.contains("controls");
        if (automatic && !saved.value("automatic_controls", false))
            throw Error("a saved page has no editing handles");
        bool before_corners = false, before_sides = false;
        if (automatic)
            page.controls = detail::initialControls(page);
        else
            for (const auto &control : saved.at("controls")) {
                before_corners = before_corners || !control.contains("music_corner");
                page.controls.push_back(
                    {control.at("id").get<std::uint64_t>(), readPoint(control.at("anchor")),
                     readPoint(control.at("position")), control.value("edited", false),
                     control.value("music_corner", -1), control.value("guide_id", -1),
                     control.value("guide_axis", -1), control.value("rectangle_side", -1),
                     control.value("marker", false), control.value("local", false)});
                restored = clearDamagedRole(page.controls.back()) || restored;
                before_sides = before_sides || !control.contains("rectangle_side");
            }
        if (present(saved, "keystone")) {
            const auto &corners = saved.at("keystone");
            if (!corners.is_array() || corners.size() != 4)
                throw Error("a keystone correction needs four corners");
            std::array<cv::Point2d, 4> keystone;
            for (std::size_t corner = 0; corner < 4; ++corner)
                keystone[corner] = readPoint(corners.at(corner));
            page.keystone = keystone;
            const auto rectangle = detail::musicRectangle(page.model);
            for (std::size_t corner = 0; corner < 4; ++corner)
                page.placed_corners[corner] =
                    saved.contains("placed_corners")
                        ? saved.at("placed_corners").at(corner).get<bool>()
                        : keystone[corner] != rectangle[corner];
        }
        if (present(saved, "seen_by_facing") && pages.size() == 2) {
            const auto &seen_saved = saved.at("seen_by_facing");
            PageResult seen;
            seen.model = readModel(seen_saved.at("model"));
            readObservations(seen_saved, seen);
            page.seen_by_facing = std::make_shared<const PageResult>(std::move(seen));
        }
        if (before_corners)
            detail::addMissingMusicCorners(page);
        if (before_sides)
            detail::markRectangleSides(page.controls);
        if (!saved.contains("placed_corners"))
            for (auto &control : page.controls)
                control.local = straightGuidePoint(control) && control.rectangle_side < 0;
        document.pages.push_back(std::move(page));
        const auto index = document.pages.size() - 1;
        if (present(saved, "custom_crop"))
            setCustomCrop(document, index, saved.at("custom_crop").get<std::array<double, 4>>());
        if (saved.contains("custom_crop_active")) {
            const auto &active = saved.at("custom_crop_active");
            if (!active.is_boolean())
                throw Error("invalid saved custom crop choice");
            document.pages[index].custom_crop_active = active.get<bool>();
        }
        if (present(saved, "folds"))
            restored =
                !readPageFolds(document, index, saved.at("folds"), analysis_size) || restored;
    }
    if (restored)
        warnings.push_back(Message("Default bounds restored due to invalid bounds.")
                               .about(document.source_path.filename().u8string()));
    auto output_options =
        readRenderData(session.value("render", json::object()), defaults.rendering);
    if (output_options.crop.empty() &&
        std::all_of(pages.begin(), pages.end(), customBeforeBothCrops))
        output_options.crop = defaults.rendering.crop;
    if (!geometry_validated && !defer_geometry) {
        RenderOptions photographed;
        photographed.crop_background = "photographed";
        for (std::size_t page = 0; page < document.pages.size(); ++page) {
            detail::checkCancelled(callbacks);
            auto &fit = document.pages[page];
            detail::validatePage(document, fit);
            const bool custom = fit.custom_crop_active;
            fit.custom_crop_active = custom || fit.custom_crop;
            (void)planCanvas(document, page, photographed);
            fit.custom_crop_active = custom;
        }
    }
    if (render)
        *render = output_options;
    detail::checkCancelled(callbacks);
    return document;
}

constexpr std::uintmax_t kProjectFileLimit = std::uintmax_t(4) << 30;
constexpr std::size_t kProjectTextLimit = std::size_t(1) << (sizeof(std::size_t) > 4 ? 34 : 31);
std::size_t projectTextLimit(std::uintmax_t bytes) {
    constexpr std::uintmax_t ratio = 256, floor = std::uintmax_t(1) << 30,
                             largest = std::numeric_limits<std::uintmax_t>::max();
    const std::uintmax_t by_ratio = bytes > largest / ratio ? largest : bytes * ratio;
    return static_cast<std::size_t>(
        std::min<std::uintmax_t>(kProjectTextLimit, std::max(floor, by_ratio)));
}

bool zstdFrame(const std::string &bytes) {
    return bytes.size() >= 4 && static_cast<unsigned char>(bytes[0]) == 0x28 &&
           static_cast<unsigned char>(bytes[1]) == 0xB5 &&
           static_cast<unsigned char>(bytes[2]) == 0x2F &&
           static_cast<unsigned char>(bytes[3]) == 0xFD;
}

struct ProjectFile {
    std::ifstream stream;
    std::string head;
    std::uintmax_t size = 0;
};
ProjectFile openProjectFile(const fs::path &path) {
    ProjectFile file;
    file.size = fs::file_size(path);
    if (file.size > kProjectFileLimit)
        throw InvalidProject(Message("project file exceeds the supported size"));
    file.stream.open(path, std::ios::binary);
    if (!file.stream)
        throw Error("cannot open project file");
    file.head.assign(4, '\0');
    file.stream.read(&file.head[0], static_cast<std::streamsize>(file.head.size()));
    file.head.resize(static_cast<std::size_t>(file.stream.gcount()));
    return file;
}

class ProjectInputBuffer final : public std::streambuf {
  public:
    ProjectInputBuffer(std::istream &source, const std::string &head, std::size_t limit)
        : source_(source), limit_(limit), context_(ZSTD_createDCtx(), ZSTD_freeDCtx) {
        if (!context_)
            throw std::bad_alloc();
        std::copy(head.begin(), head.end(), input_.begin());
        available_ = head.size();
    }

  protected:
    int_type underflow() override {
        if (gptr() && gptr() < egptr())
            return traits_type::to_int_type(*gptr());
        for (;;) {
            if (consumed_ == available_) {
                source_.read(input_.data(), static_cast<std::streamsize>(input_.size()));
                if (source_.bad())
                    throw Error("cannot read project file");
                available_ = static_cast<std::size_t>(source_.gcount());
                consumed_ = 0;
                if (!available_ && !remaining_)
                    return traits_type::eof();
            }
            ZSTD_inBuffer input{input_.data(), available_, consumed_};
            ZSTD_outBuffer output{output_.data(), output_.size(), 0};
            remaining_ = ZSTD_decompressStream(context_.get(), &output, &input);
            if (ZSTD_isError(remaining_))
                throw InvalidProject(Message("Project file appears invalid."));
            consumed_ = input.pos;
            if (output.pos > limit_ - total_)
                throw InvalidProject(Message("the project file is too large when decompressed"));
            total_ += output.pos;
            if (output.pos) {
                setg(output_.data(), output_.data(), output_.data() + output.pos);
                return traits_type::to_int_type(*gptr());
            }
            if (!available_ && remaining_)
                throw InvalidProject(Message("the project file is damaged (it ends too soon)"));
        }
    }

  private:
    std::istream &source_;
    std::size_t limit_, total_ = 0, available_ = 0, consumed_ = 0, remaining_ = 1;
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> context_;
    std::array<char, 1 << 16> input_{}, output_{};
};

std::string zstdText(std::istream &stream, const std::string &head, std::size_t limit) {
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> context(ZSTD_createDCtx(), ZSTD_freeDCtx);
    if (!context)
        throw std::bad_alloc();
    std::string text, pending = head;
    std::vector<char> piece(ZSTD_DStreamInSize()), chunk(ZSTD_DStreamOutSize());
    std::size_t remaining = 1;
    while (text.size() < limit) {
        if (pending.empty() && stream) {
            stream.read(piece.data(), static_cast<std::streamsize>(piece.size()));
            pending.assign(piece.data(), static_cast<std::size_t>(stream.gcount()));
        }
        if (pending.empty() && remaining == 0)
            break;
        ZSTD_inBuffer input{pending.data(), pending.size(), 0};
        ZSTD_outBuffer output{chunk.data(), chunk.size(), 0};
        remaining = ZSTD_decompressStream(context.get(), &output, &input);
        if (ZSTD_isError(remaining))
            throw InvalidProject(Message("Project file appears invalid."));
        text.append(chunk.data(), std::min(output.pos, limit - text.size()));
        pending.erase(0, input.pos);
        if (pending.empty() && !stream && output.pos < chunk.size()) {
            if (remaining != 0)
                throw InvalidProject(Message("the project file is damaged (it ends too soon)"));
            break;
        }
    }
    return text;
}
} // namespace

std::string readProjectText(const fs::path &path, std::size_t limit) {
    auto file = openProjectFile(path);
    auto &stream = file.stream;
    if (zstdFrame(file.head))
        return zstdText(stream, file.head,
                        std::min({limit, kProjectTextLimit, projectTextLimit(file.size)}));
    std::string text = file.head;
    std::vector<char> piece(1 << 16);
    while (text.size() < limit && stream) {
        stream.read(piece.data(),
                    static_cast<std::streamsize>(std::min(piece.size(), limit - text.size())));
        text.append(piece.data(), static_cast<std::size_t>(stream.gcount()));
    }
    text.resize(std::min(text.size(), limit));
    return text;
}
namespace {
constexpr int kMaximumProjectNesting = 64;

json parseProject(std::istream &input) {
    const json::parser_callback_t nesting = [](int depth, json::parse_event_t event, json &) {
        if ((event == json::parse_event_t::object_start ||
             event == json::parse_event_t::array_start) &&
            depth >= kMaximumProjectNesting)
            throw InvalidProject(Message("Project file appears invalid."));
        return true;
    };
    try {
        return json::parse(input, nesting);
    } catch (const json::exception &) {
        throw InvalidProject(Message("Project file appears invalid."));
    }
}
template <typename Read> auto readingProject(const Read &read) {
    try {
        return read();
    } catch (const json::exception &) {
        throw InvalidProject(Message("Project file appears invalid."));
    }
}
Message unusableRecord(const std::exception &error) {
    return dynamic_cast<const json::exception *>(&error) ? Message("Project file appears invalid.")
                                                         : describe(error);
}
} // namespace
json readProjectJson(const fs::path &path) {
    auto file = openProjectFile(path);
    if (zstdFrame(file.head)) {
        ProjectInputBuffer decompressed(file.stream, file.head, projectTextLimit(file.size));
        std::istream input(&decompressed);
        return parseProject(input);
    }
    file.stream.clear();
    file.stream.seekg(0);
    return parseProject(file.stream);
}
namespace {
class ProjectOutputBuffer : public std::streambuf {
  public:
    ProjectOutputBuffer(std::ostream &output, const fs::path &folder)
        : output_(output), folder_(folder), context_(ZSTD_createCCtx(), ZSTD_freeCCtx) {
        if (!context_)
            throw std::bad_alloc();
        check(ZSTD_CCtx_setParameter(context_.get(), ZSTD_c_compressionLevel, 1));
        setp(input_.data(), input_.data() + input_.size());
    }
    void finish() {
        if (failure_)
            std::rethrow_exception(failure_);
        flush(ZSTD_e_end);
    }

  protected:
    int_type overflow(int_type value) override {
        try {
            flush(ZSTD_e_continue);
            if (!traits_type::eq_int_type(value, traits_type::eof())) {
                *pptr() = traits_type::to_char_type(value);
                pbump(1);
            }
            return traits_type::not_eof(value);
        } catch (...) {
            failure_ = std::current_exception();
            return traits_type::eof();
        }
    }

  private:
    static void check(std::size_t result) {
        if (ZSTD_isError(result))
            throw Error("cannot compress the project: %s", ZSTD_getErrorName(result));
    }
    void flush(ZSTD_EndDirective mode) {
        ZSTD_inBuffer input{pbase(), static_cast<std::size_t>(pptr() - pbase()), 0};
        std::size_t remaining;
        do {
            ZSTD_outBuffer output{compressed_.data(), compressed_.size(), 0};
            remaining = ZSTD_compressStream2(context_.get(), &output, &input, mode);
            check(remaining);
            errno = 0;
            output_.write(compressed_.data(), static_cast<std::streamsize>(output.pos));
            if (!output_) {
                const auto error = std::error_code(errno, std::generic_category());
                throw WriteError(writeFailureReason(error, folder_),
                                 Message("cannot write project file"));
            }
        } while (input.pos < input.size || (mode == ZSTD_e_end && remaining != 0));
        setp(input_.data(), input_.data() + input_.size());
    }
    std::ostream &output_;
    fs::path folder_;
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> context_;
    std::array<char, 65536> input_{}, compressed_{};
    std::exception_ptr failure_;
};
} // namespace
void writeProjectJson(const fs::path &path, const json &value) {
    writeOutputFile(path, [&](const fs::path &temporary) {
        errno = 0;
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file)
            throw WriteError(writeFailureReason(std::error_code(errno, std::generic_category()),
                                                path.parent_path()),
                             Message("cannot write project file"));
        ProjectOutputBuffer buffer(file, path.parent_path());
        std::ostream serialized(&buffer);
        serialized << value;
        buffer.finish();
        if (!serialized)
            throw Error("cannot serialize project file");
        errno = 0;
        file.close();
        if (!file)
            throw WriteError(writeFailureReason(std::error_code(errno, std::generic_category()),
                                                path.parent_path()),
                             Message("cannot finish project file"));
        if (const auto error = flushToDisk(temporary))
            throw WriteError(writeFailureReason(error, path.parent_path()),
                             Message("cannot finish project file"));
    });
}

void saveSession(const fs::path &path, const Document &document, const RenderOptions &render) {
    FingerprintCache fingerprints;
    const auto data = sessionData(path, document, render, fingerprints);
    fingerprints.verifyUnchanged();
    writeProjectJson(path, data);
}
Document loadSession(const fs::path &path, RenderOptions *render,
                     const PipelineCallbacks &callbacks, const SettingDefaults &defaults) {
    detail::checkCancelled(callbacks);
    FingerprintCache fingerprints;
    std::vector<Message> warnings;
    auto document = readingProject([&] {
        return documentFromSession(readProjectJson(path), path, render, callbacks, fingerprints,
                                   defaults, warnings);
    });
    fingerprints.verifyUnchanged();
    for (const auto &warning : warnings)
        if (callbacks.warning)
            callbacks.warning(warning);
    return document;
}
namespace {
json modeData(const fs::path &path, const PageModeState &state, FingerprintCache &fingerprints) {
    if (!state.document || state.page >= state.document->pages.size() ||
        (!state.page_rendering.empty() &&
         state.page_rendering.size() != state.document->pages.size()) ||
        (!state.page_analysis.empty() &&
         state.page_analysis.size() != state.document->pages.size()) ||
        (!state.page_enabled.empty() && state.page_enabled.size() != state.document->pages.size()))
        throw std::invalid_argument("project contains an invalid page mode");
    json rendering = json::array(), analysis = json::array();
    for (std::size_t page = 0; page < state.document->pages.size(); ++page) {
        rendering.push_back(renderData(state.page_rendering.empty() ? state.rendering
                                                                    : state.page_rendering[page]));
        analysis.push_back(analysisData(state.page_analysis.empty() ? state.document->options
                                                                    : state.page_analysis[page]));
    }
    json result = {{"document", sessionData(path, *state.document, state.rendering, fingerprints)},
                   {"page", state.page},
                   {"page_rendering", nullptr},
                   {"page_analysis", nullptr},
                   {"page_enabled", state.page_enabled.empty()
                                        ? std::vector<bool>(state.document->pages.size(), true)
                                        : state.page_enabled}};
    result["page_rendering"] = std::move(rendering);
    result["page_analysis"] = std::move(analysis);
    return result;
}
PageModeState readModeData(const json &data, const fs::path &path,
                           const PipelineCallbacks &callbacks, FingerprintCache &fingerprints,
                           const SettingDefaults &defaults, std::vector<Message> &warnings,
                           const Document *decoded = nullptr, bool geometry_validated = false,
                           bool defer_geometry = false) {
    PageModeState state;
    auto document =
        documentFromSession(data.at("document"), path, &state.rendering, callbacks, fingerprints,
                            defaults, warnings, decoded, true, geometry_validated, defer_geometry);
    state.document = std::make_shared<Document>(std::move(document));
    state.page = data.value("page", std::size_t(0));
    if (state.page >= state.document->pages.size())
        throw Error("saved page selection is out of range");
    if (data.contains("page_rendering")) {
        const auto &settings = data.at("page_rendering");
        if (!settings.is_array() || settings.size() != state.document->pages.size())
            throw Error("saved rendering settings do not match page count");
        for (const auto &item : settings)
            state.page_rendering.push_back(readRenderData(item, defaults.rendering));
        const auto &pages = data.at("document").at("pages");
        for (std::size_t page = 0; page < state.page_rendering.size(); ++page)
            if (customBeforeBothCrops(pages.at(page)) && state.page_rendering[page].crop.empty())
                state.page_rendering[page].crop = defaults.rendering.crop;
    }
    if (data.contains("page_analysis")) {
        const auto &settings = data.at("page_analysis");
        if (!settings.is_array() || settings.size() != state.document->pages.size())
            throw Error("saved analysis settings do not match page count");
        for (const auto &item : settings)
            state.page_analysis.push_back(readAnalysisData(item, defaults.analysis));
    }
    if (data.contains("page_enabled")) {
        const auto &enabled = data.at("page_enabled");
        if (!enabled.is_array() || enabled.size() != state.document->pages.size())
            throw Error("saved enable settings do not match page count");
        for (const auto &item : enabled) {
            if (!item.is_boolean())
                throw Error("saved page enable setting must be boolean");
            state.page_enabled.push_back(item.get<bool>());
        }
    }
    return state;
}
} // namespace

const char *releaseVersion() { return DEWARPER_RELEASE_VERSION; }

void saveProject(const fs::path &path, const Project &project) {
    FingerprintCache fingerprints;
    if (!project.gui_state.is_object())
        throw std::invalid_argument("project GUI metadata must be an object");
    const auto active = project.active_image < project.images.size() ? project.active_image : 0;
    json images = json::array();
    for (const auto &image : project.images) {
        auto data = modeData(path, image, fingerprints);
        const auto cachedMode = [&](const std::optional<PageModeState> &mode, std::size_t choice) {
            if (!mode || pageMode(*image.document) == choice)
                return json(nullptr);
            if (!mode->document || pageMode(*mode->document) != choice ||
                mode->document->source_frame != image.document->source_frame ||
                comparablePath(mode->document->source_path) !=
                    comparablePath(image.document->source_path))
                throw std::invalid_argument(
                    "cached mode does not match the source image/page count");
            return modeData(path, *mode, fingerprints);
        };
        data["modes"] = {{"one", cachedMode(image.one_page, 1)},
                         {"two", cachedMode(image.two_page, 2)},
                         {"manual", cachedMode(image.manual_pages, kManualPages)}};
        images.push_back(std::move(data));
    }
    std::set<fs::path> references;
    for (const auto &image : project.images)
        references.insert(image.document->source_path);
    for (const char *key : {"pending_images", "settings_drafts"})
        if (project.gui_state.contains(key) && project.gui_state.at(key).is_array())
            for (const auto &entry : project.gui_state.at(key))
                if (entry.is_object() && entry.contains("source") && entry.at("source").is_string())
                    references.insert(fs::u8path(entry.at("source").get<std::string>()));
    json source_references = json::array();
    for (const auto &source : references) {
        if (sameFile(path, source))
            throw Error("project file must not overwrite a source image");
        auto reference = savedLocation(fs::absolute(source), path);
        reference["path"] = source.generic_u8string();
        source_references.push_back(std::move(reference));
    }
    fingerprints.verifyUnchanged();
    json document = {
        {"format", "dewarper-project"},
        {"version", kSavedVersion},
        {"created_with", project.created_with.empty() ? releaseVersion() : project.created_with},
        {"last_saved_with", releaseVersion()},
        {"active_image", active},
        {"output_directory", project.output_directory.generic_u8string()},
        {"diagnostics_directory", project.diagnostics_directory.generic_u8string()},
        {"crop_algorithm", project.layer_crops ? "layers" : "paper"},
        {"gui_state", project.gui_state},
        {"source_references", nullptr},
        {"images", nullptr}};
    document["source_references"] = std::move(source_references);
    document["images"] = std::move(images);
    if (active < project.images.size()) {
        const auto &image = *project.images[active].document;
        json reference = {{"path", image.source_path.generic_u8string()},
                          {"frame", image.source_frame}};
        const auto known = detail::sourceFingerprints(image);
        if (known && !known->content.empty())
            reference.update(
                {{"content_fingerprint_algorithm", detail::content_fingerprint_algorithm},
                 {"content_fingerprint", known->content}});
        document["active_source"] = std::move(reference);
    }
    writeProjectJson(path, document);
}
namespace {
PendingImage waitingImage(fs::path source, std::size_t frame, std::size_t frame_count, bool enabled,
                          const RenderOptions &rendering, bool custom, bool keeps_automatic_crop,
                          const AnalysisOptions &analysis) {
    PendingImage image;
    image.source = std::move(source);
    image.frame = frame;
    image.frame_count = frame_count;
    image.inspected = true;
    image.enabled = enabled;
    image.crop_mode = custom ? 3 : cropModeIndex(rendering.crop);
    if (custom && keeps_automatic_crop)
        image.automatic_crop_mode = cropModeIndex(rendering.crop);
    image.extra_crop_margin = rendering.extra_crop_margin;
    if (validCropBackground(rendering.crop_background))
        image.crop_background = rendering.crop_background;
    image.export_geometry = exportGeometry(rendering);
    image.applied_settings = settingsDraftOf(analysis, rendering);
    return image;
}
std::optional<json> waitingAgain(const json &data, const fs::path &path,
                                 const SettingDefaults &defaults) {
    try {
        const auto &document = data.at("document");
        const auto &source = document.at("source");
        const auto listed = source.value("listed_frames", std::size_t{0});
        const auto frame_count = listed ? listed : source.value("frame_count", std::size_t{1});
        bool enabled = true;
        if (data.contains("page_enabled") && data.at("page_enabled").is_array()) {
            bool any = false, readable = false;
            for (const auto &page : data.at("page_enabled"))
                if (page.is_boolean()) {
                    readable = true;
                    any = any || page.get<bool>();
                }
            enabled = any || !readable;
        }
        const auto &fallback = defaults.rendering;
        const auto saved = data.contains("page_rendering") &&
                                   data.at("page_rendering").is_array() &&
                                   !data.at("page_rendering").empty()
                               ? data.at("page_rendering").at(0)
                               : document.value("render", json::object());
        RenderOptions rendering;
        rendering.crop = savedCrop(saved.value("crop", fallback.crop));
        rendering.extra_crop_margin = saved.value("extra_crop_margin", fallback.extra_crop_margin);
        rendering.crop_background = saved.value("crop_background", fallback.crop_background);
        const auto width = !saved.contains("width")                ? fallback.width.value_or(0)
                           : saved.at("width").is_number_integer() ? saved.at("width").get<int>()
                                                                   : 0;
        if (width)
            rendering.width = width;
        rendering.scale = saved.value("scale", fallback.scale);
        rendering.height = saved.value("height", fallback.height);
        rendering.quarter_turns = saved.value("quarter_turns", fallback.quarter_turns);
        rendering.diagnostic = saved.value("diagnostic", fallback.diagnostic);
        const auto first_page = document.contains("pages") && !document.at("pages").empty()
                                    ? document.at("pages").at(0)
                                    : json::object();
        const bool custom =
            first_page.value("custom_crop_active", customBeforeBothCrops(first_page));
        const auto saved_analysis = document.value("analysis", json::object());
        auto analysis = defaults.analysis;
        const auto choice = [&](const char *key, std::optional<bool> &flag) {
            if (saved_analysis.contains(key)) {
                const auto &value = saved_analysis.at(key);
                flag = value.is_boolean() ? std::optional<bool>(value.get<bool>()) : std::nullopt;
            }
        };
        choice("music", analysis.music);
        choice("crinkled", analysis.crinkled);
        analysis.correction = savedCorrection(saved_analysis, defaults.analysis.correction, false);
        if (saved_analysis.contains("page_count")) {
            const auto &pages = saved_analysis.at("page_count");
            analysis.page_count = pages.is_number_integer() && pages.get<int>()
                                      ? std::optional<int>(pages.get<int>())
                                      : std::nullopt;
        }
        if (saved_analysis.contains("page_boundary")) {
            analysis.boundary = PageBoundary{};
            try {
                analysis.boundary = detail::boundaryFromJson(saved_analysis.at("page_boundary"));
            } catch (const std::exception &) {
            }
        }
        setOrientationChoice(analysis, detail::savedOrientation(
                                           saved_analysis, orientationChoice(defaults.analysis)));
        analysis.analysis_size =
            saved_analysis.value("analysis_size", defaults.analysis.analysis_size);
        return pendingImageJson(waitingImage(
            resolveSavedSource(source, path), source.value("frame", std::size_t{0}), frame_count,
            enabled, rendering, custom, first_page.contains("custom_crop_active"), analysis));
    } catch (const std::exception &) {
        return std::nullopt;
    }
}
} // namespace

void returnToWaiting(BatchProject &project, std::size_t index) {
    const auto &image = project.images.at(index);
    const auto &document = *image.document;
    bool enabled = false;
    for (std::size_t page = 0; page < document.pages.size(); ++page)
        enabled = enabled || image.pageEnabled(page);
    project.pending_images.push_back(waitingImage(
        document.source_path, document.source_frame, listedFrameCount(document), enabled,
        image.renderOptions(0), !document.pages.empty() && document.pages[0].custom_crop_active,
        true, document.options));
    project.images.erase(project.images.begin() + static_cast<std::ptrdiff_t>(index));
    if (project.active_image > index)
        --project.active_image;
    project.active_image =
        std::min(project.active_image, project.images.empty() ? 0 : project.images.size() - 1);
}

namespace {
class ProjectValidation {
  public:
    ProjectValidation(const fs::path &path, const SettingDefaults &defaults,
                      const ProjectValidationCache &cache)
        : path_(path), cache_(cache) {
        if (!cache.read && !cache.write)
            return;
        fingerprint_ = detail::fileFingerprint(path);
        const json identity = {
            {"source", fs::weakly_canonical(fs::absolute(path)).generic_u8string()},
            {"frame", 0},
            {"page", 0},
            {"maximum", {0, 0}},
            {"purpose", "project-validation-1"},
            {"project", fingerprint_},
            {"renderer", detail::backendValidationVersion()},
            {"analysis_defaults", analysisData(defaults.analysis)},
            {"render_defaults", renderData(defaults.rendering)},
            {"diagnostics_defaults", defaults.diagnostics_directory.generic_u8string()}};
        identity_ = identity.dump();
        certificate_ = {{"format", "dewarper-project-validation-1"}, {"identity", identity_}};
        try {
            if (cache.read)
                if (const auto saved = cache.read(identity_))
                    accepted_ = *saved == certificate_;
        } catch (const OperationCancelled &) {
            throw;
        } catch (const std::exception &) {
        }
    }
    bool accepted() const { return accepted_; }
    void finish(const Project &project, bool fully_validated) const {
        if (identity_.empty())
            return;
        if (detail::fileFingerprint(path_) != fingerprint_)
            throw Error("the project file changed while it was opened; open it again");
        if (!fully_validated || accepted_ || !project.load_warnings.empty() || !cache_.write)
            return;
        try {
            cache_.write(identity_, certificate_);
        } catch (const OperationCancelled &) {
            throw;
        } catch (const std::exception &) {
        }
    }

  private:
    fs::path path_;
    const ProjectValidationCache &cache_;
    std::string fingerprint_, identity_;
    json certificate_;
    bool accepted_ = false;
};

std::size_t activeImage(const json &saved, const std::vector<ProjectImage> &images,
                        const std::vector<std::optional<std::size_t>> &opened,
                        const std::vector<SourceRelocation> &relocations) {
    const auto active_source = saved.find("active_source");
    if (!images.empty() && active_source != saved.end() && active_source->is_object()) {
        const auto text = [&](const char *key) {
            const auto value = active_source->find(key);
            return value != active_source->end() && value->is_string() ? value->get<std::string>()
                                                                       : std::string();
        };
        auto path_text = text("path");
        for (const auto &relocation : relocations)
            if (fs::u8path(path_text) == relocation.from) {
                path_text = relocation.to.generic_u8string();
                break;
            }
        const auto path = path_text.empty() ? fs::path() : comparablePath(fs::u8path(path_text));
        const auto frame_value = active_source->find("frame");
        const auto frame = frame_value != active_source->end() && frame_value->is_number_unsigned()
                               ? frame_value->get<std::size_t>()
                               : std::size_t{0};
        const auto content =
            text("content_fingerprint_algorithm") == detail::content_fingerprint_algorithm
                ? text("content_fingerprint")
                : std::string();
        std::optional<std::size_t> found;
        int best = -1;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto &document = *images[i].document;
            const bool named = !path.empty() && document.source_frame == frame &&
                               document.source_path.filename() == path.filename();
            const auto known =
                content.empty() ? std::nullopt : detail::sourceFingerprints(document);
            const bool same_content = known && known->content == content;
            const int match = named && document.source_path == path ? 3
                              : named && same_content               ? 2
                              : named                               ? 1
                              : same_content                        ? 0
                                                                    : -1;
            if (match > best) {
                best = match;
                found = i;
            }
        }
        if (found)
            return *found;
    }
    const auto index = saved.find("active_image");
    if (index != saved.end() && index->is_number_unsigned() &&
        index->get<std::size_t>() < opened.size())
        for (auto i = index->get<std::size_t>() + 1; i-- > 0;)
            if (opened[i])
                return *opened[i];
    return 0;
}
} // namespace

namespace {
Project openProject(const fs::path &path, const PipelineCallbacks &callbacks,
                    const SettingDefaults &defaults, const ProjectValidationCache &validation_cache,
                    ProjectGeometryValidation geometry_validation) {
    detail::checkCancelled(callbacks);
    ProjectValidation validation(path, defaults, validation_cache);
    const bool defer_geometry = geometry_validation == ProjectGeometryValidation::OnUse;
    FingerprintCache fingerprints;
    const auto saved = readProjectJson(path);
    Project project;
    if (saved.value("format", "") == "dewarper-session") {
        RenderOptions rendering;
        auto document = documentFromSession(saved, path, &rendering, callbacks, fingerprints,
                                            defaults, project.load_warnings, nullptr, true,
                                            validation.accepted(), defer_geometry);
        try {
            if (!defer_geometry)
                detail::checkOlderSource(document);
            project.images.emplace_back(std::make_shared<Document>(std::move(document)), rendering,
                                        0);
        } catch (const SourceApparentlyChanged &) {
            const auto entry = waitingAgain(json{{"document", saved}}, path, defaults);
            if (!entry)
                throw;
            project.gui_state["pending_images"] = json::array({*entry});
            ++project.apparently_changed;
            project.load_warnings.push_back(sourceApparentlyChangedWarning(
                fs::u8path(entry->at("source").get<std::string>()).filename().u8string()));
        }
        setLayerCrops(project, true);
        fingerprints.verifyUnchanged();
        validation.finish(project, !defer_geometry);
        return project;
    }
    requireReadableVersion(saved, "dewarper-project");
    const auto readDirectory = [&](const char *key, const fs::path &otherwise) {
        if (!saved.contains(key))
            return otherwise;
        auto directory = fs::u8path(saved.at(key).get<std::string>());
        if (!directory.empty() && directory.is_relative())
            directory = fs::absolute(path).parent_path() / directory;
        return directory;
    };
    project.created_with = saved.value("created_with", std::string("before alpha4"));
    project.output_directory = readDirectory("output_directory", {});
    project.diagnostics_directory =
        readDirectory("diagnostics_directory", defaults.diagnostics_directory);
    project.layer_crops = true;
    project.gui_state = saved.value("gui_state", json::object());
    if (!project.gui_state.is_object() || !saved.contains("images") ||
        !saved.at("images").is_array())
        throw InvalidProject(Message("Project file appears invalid."));
    const auto &images = saved.at("images");
    std::vector<SourceRelocation> relocations;
    const auto rememberSource = [&](const json &source) {
        const auto resolved = resolveSavedSource(source, path);
        relocations.push_back(
            {fs::u8path(source.at("absolute_path").get<std::string>()), resolved});
        if (source.contains("path") && source.at("path").is_string())
            relocations.push_back({fs::u8path(source.at("path").get<std::string>()), resolved});
    };
    for (const auto &image : images) {
        try {
            rememberSource(image.at("document").at("source"));
        } catch (const std::exception &) {
        }
    }
    if (saved.contains("source_references") && saved.at("source_references").is_array())
        for (const auto &source : saved.at("source_references")) {
            try {
                rememberSource(source);
            } catch (const std::exception &) {
            }
        }
    if (!saved.contains("source_references") && project.gui_state.contains("pending_images") &&
        project.gui_state.at("pending_images").is_array()) {
        const auto completed_relocations = relocations;
        for (const auto &pending : project.gui_state.at("pending_images")) {
            if (!pending.is_object() || !pending.contains("source") ||
                !pending.at("source").is_string())
                continue;
            const auto previous = fs::u8path(pending.at("source").get<std::string>());
            std::set<fs::path> candidates;
            for (const auto &moved : completed_relocations) {
                if (previous.parent_path() != moved.from.parent_path())
                    continue;
                const auto candidate = moved.to.parent_path() / previous.filename();
                std::error_code error;
                if (fs::exists(candidate, error))
                    candidates.insert(comparablePath(candidate));
            }
            if (candidates.size() == 1)
                relocations.push_back({previous, *candidates.begin()});
        }
    }
    relocateProjectRecords(project.gui_state, relocations);
    struct Opening {
        std::optional<ProjectImage> image;
        Message error;
        std::vector<Message> warnings;
        bool apparently_changed = false;
    };
    std::vector<Opening> openings(images.size());
    std::mutex callback_mutex, progress_mutex;
    const auto shared = detail::serializedCallbacks(callbacks, callback_mutex);
    std::size_t started = 0;
    detail::parallelTasks(static_cast<int>(images.size()), [&](int index) {
        {
            std::lock_guard<std::mutex> lock(progress_mutex);
            detail::progress(
                shared, Message("Opening project image %zu of %zu…", ++started, images.size()));
        }
        const auto &data = images[static_cast<std::size_t>(index)];
        auto &opening = openings[static_cast<std::size_t>(index)];
        try {
            ProjectImage image;
            static_cast<PageModeState &>(image) =
                readModeData(data, path, shared, fingerprints, defaults, opening.warnings, nullptr,
                             validation.accepted(), defer_geometry);
            if (data.contains("modes")) {
                const auto &modes = data.at("modes");
                for (const auto &[name, choice, kept] :
                     {std::tuple("one", 1, &image.one_page), std::tuple("two", 2, &image.two_page),
                      std::tuple("manual", kManualPages, &image.manual_pages)}) {
                    const auto value = modes.value(name, json());
                    if (value.is_null())
                        continue;
                    auto mode =
                        readModeData(value, path, shared, fingerprints, defaults, opening.warnings,
                                     image.document.get(), validation.accepted(), defer_geometry);
                    if (pageMode(*mode.document) != static_cast<std::size_t>(choice))
                        throw Error("saved mode does not match its page count");
                    *kept = std::move(mode);
                }
            }
            if (!defer_geometry)
                detail::checkOlderSource(*image.document);
            opening.image = std::move(image);
        } catch (const OperationCancelled &) {
            throw;
        } catch (const SourceApparentlyChanged &error) {
            opening.error = describe(error);
            opening.apparently_changed = true;
        } catch (const std::exception &error) {
            opening.error = unusableRecord(error);
        }
    });
    std::vector<std::optional<std::size_t>> opened;
    auto waiting = project.gui_state.value("pending_images", json::array());
    bool corrected_again = false;
    for (std::size_t index = 0; index < images.size(); ++index) {
        auto &opening = openings[index];
        if (opening.image) {
            opened.push_back(project.images.size());
            project.images.push_back(std::move(*opening.image));
            std::vector<Message> said;
            for (const auto &warning : opening.warnings)
                if (std::find(said.begin(), said.end(), warning) == said.end()) {
                    said.push_back(warning);
                    project.load_warnings.push_back(warning);
                }
            continue;
        }
        opened.push_back(std::nullopt);
        corrected_again = true;
        const auto entry = waitingAgain(images[index], path, defaults);
        if (entry && opening.apparently_changed) {
            ++project.apparently_changed;
            project.load_warnings.push_back(sourceApparentlyChangedWarning(
                fs::u8path(entry->at("source").get<std::string>()).filename().u8string()));
            waiting.push_back(*entry);
            continue;
        }
        ++project.corrections_lost;
        if (entry) {
            project.load_warnings.push_back(
                Message("its saved correction could not be used (%s); it will be corrected again.",
                        opening.error)
                    .about(
                        fs::u8path(entry->at("source").get<std::string>()).filename().u8string()));
            waiting.push_back(*entry);
        } else
            project.load_warnings.push_back(
                Message("An image: its saved correction could not be used (%s).", opening.error));
    }
    if (corrected_again) {
        project.gui_state["pending_images"] = std::move(waiting);
        if (project.gui_state.contains("settings_drafts")) {
            json drafts = json::array();
            for (auto draft : project.gui_state.at("settings_drafts")) {
                const auto image = draft.value("image", std::size_t(0));
                if (image < opened.size() && opened[image]) {
                    draft["image"] = *opened[image];
                    drafts.push_back(std::move(draft));
                }
            }
            project.gui_state["settings_drafts"] = std::move(drafts);
        }
    }
    project.active_image = activeImage(saved, project.images, opened, relocations);
    setLayerCrops(project, project.layer_crops);
    fingerprints.verifyUnchanged();
    validation.finish(project, !defer_geometry);
    return project;
}
} // namespace

Project loadProject(const fs::path &path, const PipelineCallbacks &callbacks,
                    const SettingDefaults &defaults, const ProjectValidationCache &validation_cache,
                    ProjectGeometryValidation geometry_validation) {
    return readingProject([&] {
        return openProject(path, callbacks, defaults, validation_cache, geometry_validation);
    });
}
} // namespace dewarper
