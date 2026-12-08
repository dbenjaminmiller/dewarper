#pragma once
#include "dewarper/pipeline.hpp"
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace dewarper::gui {
enum class CacheImageFormat { Png = 0, Jpeg100 = 1, Jpeg90 = 2, Jpeg80 = 3, Jpeg60 = 4 };

inline bool validCacheImageFormat(int value) { return value >= 0 && value <= 4; }

inline int cacheJpegQuality(CacheImageFormat format) {
    switch (format) {
    case CacheImageFormat::Jpeg100:
        return 100;
    case CacheImageFormat::Jpeg90:
        return 90;
    case CacheImageFormat::Jpeg80:
        return 80;
    case CacheImageFormat::Jpeg60:
        return 60;
    case CacheImageFormat::Png:
        return 0;
    }
    throw std::invalid_argument("invalid cached image format");
}

class PreviewDiskStore {
  public:
    explicit PreviewDiskStore(std::size_t budget = std::size_t(4) << 30,
                              std::filesystem::path temporary_parent = {});
    ~PreviewDiskStore();
    PreviewDiskStore(const PreviewDiskStore &) = delete;
    PreviewDiskStore &operator=(const PreviewDiskStore &) = delete;

    static void useTemporaryFolder(std::filesystem::path folder);
    static void removeAbandoned(const std::filesystem::path &folder) noexcept;

    void setImageFormat(CacheImageFormat format);
    CacheImageFormat imageFormat() const;
    static nlohmann::json describeCanvas(const Canvas &canvas);
    static Canvas restoreCanvas(const nlohmann::json &canvas);
    bool needsSourceRender(const std::string &identity) const;
    void transcodeExisting(const PipelineCallbacks &callbacks = {});
    bool retirementDue() const noexcept;
    void pruneRetired() noexcept;
    void clearAndSuspend() noexcept;
    void suspend() noexcept;
    bool setDirectory(const std::filesystem::path &path, bool persistent);
    std::string sessionIdentity();
    void activate(const std::string &identity) noexcept;
    std::optional<nlohmann::json> readMetadata(const std::string &identity,
                                               const std::string &replacement_identity = {});
    bool writeMetadata(const std::string &identity, const nlohmann::json &value);
    bool setMetadata(const std::string &identity, const nlohmann::json &metadata);
    bool write(const std::string &identity, const Preview &preview,
               const nlohmann::json &metadata = nullptr);
    std::optional<Preview> read(const std::string &identity, nlohmann::json *metadata = nullptr,
                                const std::string &replacement_identity = {});

  private:
    friend struct PreviewCacheLocation;
    std::optional<bool> sourceRefreshStatus(const std::string &identity) const;
    class State;
    std::unique_ptr<State> state_;
};
} // namespace dewarper::gui
