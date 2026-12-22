#pragma once
#include "dewarper/messages.hpp"
#include "dewarper/orientation.hpp"
#include <opencv2/core.hpp>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <cstddef>
#include <array>
#include <vector>

namespace dewarper {
namespace detail {
struct SourceIdentity;
class SourcePyramid;
} // namespace detail
struct ImageMetadata {
    double x_dpi = 0, y_dpi = 0;
    std::vector<unsigned char> icc;
    std::optional<double> focal_length; // pixels
};
struct CaptureMetadata {
    std::string make, model, lens, software;
    std::string captured, captured_subseconds;
    std::optional<int> orientation, file_source, focal_plane_unit;
    std::optional<double> focal_length, focal_length_35mm, digital_zoom, focal_plane_x_resolution;
    std::optional<double> subject_distance, focus_distance_near, focus_distance_far; // metres
    std::optional<double> measured_depth;                                            // cm
    std::optional<double> focus_position, focus_confidence;
    std::optional<bool> focus_stable;
    std::optional<cv::Vec3d> acceleration;
    std::optional<cv::Size> sensor_size;
};
struct InputImage {
    cv::Mat bgr;
    ImageMetadata metadata;
    std::shared_ptr<const detail::SourceIdentity> source_identity;
    std::size_t source_frame_count = 1;
    int automatic_quarter_turns = 0;
    TextScript script = TextScript::Latin;
    bool damaged = false;
    std::shared_ptr<detail::SourcePyramid> pyramid;
};
struct SourceInfo {
    std::size_t frame_count = 1;
};
class SourceInspection {
  public:
    const SourceInfo &info() const { return info_; }
    const std::vector<std::size_t> &frames() const { return frames_; }
    bool matches(const std::filesystem::path &path) const;
    std::optional<PageOrientation> orientation(std::size_t frame) const;
    void keepOrientation(std::size_t frame, const PageOrientation &orientation) const;

  private:
    friend std::shared_ptr<const SourceInspection> inspectImageSource(const std::filesystem::path &,
                                                                      bool);
    std::filesystem::path source_;
    std::uintmax_t bytes_ = 0;
    std::filesystem::file_time_type modified_;
    std::array<std::uint64_t, 4> changed_{};
    SourceInfo info_;
    std::vector<std::size_t> frames_;
    mutable std::mutex orientations_mutex_;
    mutable std::map<std::size_t, PageOrientation> orientations_;
};
std::shared_ptr<const SourceInspection> inspectImageSource(const std::filesystem::path &path,
                                                           bool ignore_thumbnails);

SourceInfo inspectSource(const std::filesystem::path &path);
cv::Size inspectImageSize(const std::filesystem::path &path, std::size_t source_frame = 0);
std::vector<std::size_t> tiffThumbnails(const std::filesystem::path &path);
InputImage readImage(const std::filesystem::path &path, std::size_t source_frame = 0,
                     std::optional<int> quarter_turns = std::nullopt,
                     const SourceInspection *inspection = nullptr,
                     const std::function<void()> &checkpoint = {});
void turnUpright(InputImage &image, std::size_t source_frame = 0,
                 const SourceInspection *inspection = nullptr);
inline constexpr int maximum_export_side = 300000;
inline constexpr const char *export_too_large_message =
    N_("Output image resolution goes beyond maximum allowable dimensions. Check export settings.");
class ExportTooLarge : public Error {
  public:
    ExportTooLarge() : Error(Message::fromTable(export_too_large_message)) {}
};

class WriteError : public Error {
  public:
    enum class Reason { DiskFull, NoPermission, Other };
    WriteError(Reason reason, Message message) : Error(std::move(message)), reason_(reason) {}
    Reason reason() const { return reason_; }

  private:
    Reason reason_;
};
class SourceChanged : public Error {
  public:
    using Error::Error;
};
class NotAnImage : public Error {
  public:
    using Error::Error;
};

void raiseOpenFileLimit();
void keepLargeBlocksMapped();

WriteError::Reason writeFailureReason(std::error_code error, const std::filesystem::path &folder);
[[noreturn]] void throwWriteError(const std::filesystem::filesystem_error &error,
                                  const std::filesystem::path &folder);
bool sameFile(const std::filesystem::path &first, const std::filesystem::path &second);
class OutputStage {
  public:
    enum Kind { Write, Export };
    explicit OutputStage(const std::filesystem::path &folder, Kind kind = Write);
    ~OutputStage();
    OutputStage(const OutputStage &) = delete;
    OutputStage &operator=(const OutputStage &) = delete;
    const std::filesystem::path &path() const { return path_; }

  private:
    std::filesystem::path path_;
    Kind kind_;
};
void removeExportStages();
bool publishOutputFile(const std::filesystem::path &temporary,
                       const std::filesystem::path &destination, bool overwrite,
                       const std::vector<std::filesystem::path> &protected_sources = {});
void writeOutputFile(const std::filesystem::path &path,
                     const std::function<void(const std::filesystem::path &)> &writer,
                     bool overwrite = true,
                     const std::vector<std::filesystem::path> &protected_sources = {});
std::error_code flushToDisk(const std::filesystem::path &path);
std::filesystem::path uniqueOutputDirectory(const std::filesystem::path &wanted);
std::filesystem::path writeDiagnosticImage(const std::filesystem::path &folder,
                                           const std::filesystem::path &source,
                                           const std::string &artifact_name, const cv::Mat &pixels,
                                           const std::vector<int> &encoding_parameters = {});
std::filesystem::path writeDiagnosticText(const std::filesystem::path &folder,
                                          const std::filesystem::path &source,
                                          const std::string &artifact_name,
                                          const std::string &text);
void publishDiagnostics(const std::filesystem::path &staged,
                        const std::filesystem::path &destination);

void writeFileWhole(const std::filesystem::path &path, const std::string &text);

void writeTiffRows(const std::filesystem::path &path, cv::Size size, const ImageMetadata &metadata,
                   const std::function<cv::Mat(int, int)> &rows, int channels = 3);
void writeTiffRowsUnpublished(const std::filesystem::path &path, cv::Size size,
                              const ImageMetadata &metadata,
                              const std::function<cv::Mat(int, int)> &rows, int channels = 3);
void writeTiff(const std::filesystem::path &path, const cv::Mat &bgr,
               const ImageMetadata &metadata);
CaptureMetadata readCaptureMetadata(const std::filesystem::path &path);

std::vector<unsigned char> encodeGroup4(const cv::Mat &ink);
cv::Mat decodeGroup4(const std::vector<unsigned char> &strip, cv::Size size);
void writeBilevelTiff(const std::filesystem::path &path, const cv::Mat &ink,
                      const ImageMetadata &metadata);
} // namespace dewarper
