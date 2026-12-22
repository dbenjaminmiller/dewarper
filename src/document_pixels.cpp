#include "pipeline_internal.hpp"
#include "cache_memory.hpp"
#include "gpu_render.hpp"
#include "source_pyramid.hpp"
#include "source_stamp.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <system_error>

namespace dewarper {
namespace detail {
namespace {
bool isExistingFile(const fs::path &path) {
    std::error_code error;
    (void)fs::file_size(path, error);
    if (error)
        return false;
    (void)fs::last_write_time(path, error);
    return !error;
}
std::size_t matrixBytes(const cv::Mat &matrix) { return matrix.total() * matrix.elemSize(); }
std::size_t references(const cv::Mat &matrix) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc11-extensions"
#endif
    return static_cast<std::size_t>(CV_XADD(&matrix.u->refcount, 0));
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
}
} // namespace

std::shared_ptr<SourcePyramid> SourcePyramid::make() {
    auto pyramid = std::make_shared<SourcePyramid>();
    pyramid->residency_ = CacheResidency::track([weak = std::weak_ptr<SourcePyramid>(pyramid)] {
        const auto owner = weak.lock();
        if (!owner)
            return false;
        std::unique_lock<std::mutex> lock(owner->mutex_, std::try_to_lock);
        if (!lock)
            return false;
        owner->halvings_.clear();
        owner->residency_->setBytes(0);
        return true;
    });
    return pyramid;
}
std::vector<cv::Mat> SourcePyramid::levels(const cv::Mat &source, int last) {
    std::vector<cv::Mat> levels{source};
    if (last < 1)
        return levels;
    residency_->touch();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (source.data != halved_ || source.size() != halved_size_)
            halvings_.clear();
        halved_ = source.data;
        halved_size_ = source.size();
        while (static_cast<int>(halvings_.size()) < last) {
            cv::Mat half;
            cv::pyrDown(halvings_.empty() ? source : halvings_.back(), half);
            halvings_.push_back(half);
        }
        std::size_t bytes = 0;
        for (const auto &half : halvings_)
            bytes += matrixBytes(half);
        residency_->setBytes(bytes);
        levels.insert(levels.end(), halvings_.begin(), halvings_.begin() + last);
    }
    CacheMemory::instance().trim(residency_.get());
    return levels;
}
bool SourcePyramid::inUse() {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    return !lock || std::any_of(halvings_.begin(), halvings_.end(),
                                [](const cv::Mat &half) { return references(half) > 1; });
}

struct PixelStore {
    fs::path path;
    std::size_t frame = 0;
    int quarter_turns = 0;
    TextScript script = TextScript::Latin;
    cv::Size source_size;
    double analysis_scale = 1.;
    std::optional<std::size_t> frame_count;

    std::mutex mutex;
    InputImage image;
    cv::Mat analysis, gray;
    std::vector<cv::Mat> retired;
    std::shared_ptr<CacheResidency> residency;

    SourceFingerprints fingerprints;
    std::optional<SourceStamp> verified_at;
    std::mutex fingerprints_mutex;
};

namespace {
std::size_t loadedBytes(const PixelStore &store);
bool externallyReferenced(const PixelStore &store, const cv::Mat &raster) {
    if (raster.empty())
        return false;
    if (!raster.u)
        return true;
    std::size_t owned = 0;
    for (const auto *current : {&store.image.bgr, &store.analysis, &store.gray})
        owned += current->u == raster.u;
    for (const auto &retired : store.retired)
        owned += retired.u == raster.u;
    return references(raster) > owned;
}
void releaseUnusedRetired(PixelStore &store) {
    std::vector<cv::UMatData *> unused;
    for (const auto &raster : store.retired)
        if (raster.u && !externallyReferenced(store, raster))
            unused.push_back(raster.u);
    store.retired.erase(std::remove_if(store.retired.begin(), store.retired.end(),
                                       [&](const cv::Mat &raster) {
                                           return !raster.u ||
                                                  std::find(unused.begin(), unused.end(),
                                                            raster.u) != unused.end();
                                       }),
                        store.retired.end());
}
void retirePixels(PixelStore &store) {
    store.retired.reserve(store.retired.size() + 3);
    for (auto *raster : {&store.image.bgr, &store.analysis, &store.gray})
        if (!raster->empty())
            store.retired.push_back(std::move(*raster));
    store.image.pyramid.reset();
    releaseUnusedRetired(store);
}
void releaseIdlePixels(PixelStore &store) {
    releaseUnusedRetired(store);
    for (const auto *raster : {&store.image.bgr, &store.analysis, &store.gray})
        if (externallyReferenced(store, *raster))
            return;
    if (!store.retired.empty() || (store.image.pyramid && store.image.pyramid->inUse()))
        return;
    store.image.bgr.release();
    store.image.pyramid.reset();
    store.analysis.release();
    store.gray.release();
}
class PixelMemory {
  public:
    static PixelMemory &instance() {
        static PixelMemory memory;
        return memory;
    }
    void add(const std::shared_ptr<PixelStore> &store) {
        std::lock_guard<std::mutex> store_lock(store->mutex);
        store->residency = CacheResidency::track([weak = std::weak_ptr<PixelStore>(store)] {
            auto owner = weak.lock();
            if (!owner)
                return false;
            std::unique_lock<std::mutex> lock(owner->mutex, std::try_to_lock);
            if (!lock)
                return false;
            retirePixels(*owner);
            owner->residency->setBytes(loadedBytes(*owner));
            return true;
        });
        store->residency->setBytes(loadedBytes(*store));
        std::lock_guard<std::mutex> lock(mutex_);
        stores_.erase(std::remove_if(stores_.begin(), stores_.end(),
                                     [](const auto &weak) { return weak.expired(); }),
                      stores_.end());
        stores_.push_back(store);
    }
    void touch(PixelStore &store) { store.residency->touch(); }
    void trim(const PixelStore *keep) {
        CacheMemory::instance().trim(keep ? keep->residency.get() : nullptr);
    }
    void releaseIdle() {
        std::vector<std::shared_ptr<PixelStore>> stores;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto &weak : stores_)
                if (auto store = weak.lock())
                    stores.push_back(std::move(store));
        }
        for (const auto &store : stores) {
            std::unique_lock<std::mutex> lock(store->mutex, std::try_to_lock);
            if (!lock)
                continue;
            releaseIdlePixels(*store);
            store->residency->setBytes(loadedBytes(*store));
        }
    }

  private:
    std::mutex mutex_;
    std::vector<std::weak_ptr<PixelStore>> stores_;
};

std::size_t loadedBytes(const PixelStore &store) {
    std::vector<const unsigned char *> counted;
    std::size_t bytes = 0;
    const auto add = [&](const cv::Mat &mat) {
        if (!mat.empty() &&
            std::find(counted.begin(), counted.end(), mat.datastart) == counted.end()) {
            counted.push_back(mat.datastart);
            bytes += matrixBytes(mat);
        }
    };
    add(store.image.bgr);
    add(store.analysis);
    add(store.gray);
    for (const auto &mat : store.retired)
        add(mat);
    return bytes;
}

std::string sourceName(const PixelStore &store) { return store.path.filename().u8string(); }

std::string bytesAt(const fs::path &path, const SourceStamp &stamp) {
    if (sourceStamp(path) != stamp)
        throw SourceChanged(Message("source image changed while it was being read"));
    auto bytes = cachedFileFingerprint(path);
    if (sourceStamp(path) != stamp)
        throw SourceChanged(Message("source image changed while it was being read"));
    return bytes;
}

std::optional<InputImage> decodedToCompare(const fs::path &path, std::size_t frame,
                                           int quarter_turns) {
    try {
        return readImage(path, frame, quarter_turns);
    } catch (const SourceChanged &) {
        throw;
    } catch (const Error &) {
        return std::nullopt;
    } catch (const std::out_of_range &) {
        return std::nullopt;
    }
}

struct SourceLayout {
    cv::Size size;
    std::optional<std::size_t> frame_count;
    bool matches(const InputImage &image) const {
        return image.bgr.size() == size &&
               (!frame_count || image.source_frame_count == *frame_count);
    }
};
SourceLayout layoutOf(const PixelStore &store) { return {store.source_size, store.frame_count}; }

enum class Holding { Same, Other, ApparentlyChanged };
struct HeldContent {
    Holding holding;
    std::string bytes, content;
    SourceStamp stamp;
};
HeldContent heldContent(const SourceFingerprints &expected, const SourceLayout &layout,
                        const fs::path &path, std::size_t frame, int quarter_turns) {
    return readSteadily([&] {
        HeldContent held{Holding::Same, {}, {}, sourceStamp(path)};
        held.bytes = bytesAt(path, held.stamp);
        if (expected.known(held.bytes))
            return held;
        const auto current = decodedToCompare(path, frame, quarter_turns);
        if (current && current->source_identity->stamp != held.stamp)
            throw SourceChanged(Message("source image changed while it was being read"));
        if (current)
            held.content = contentFingerprint(current->bgr);
        if (expected.content.empty())
            held.holding =
                current && layout.matches(*current) ? Holding::Same : Holding::ApparentlyChanged;
        else if (!current || held.content != expected.content)
            held.holding = Holding::Other;
        return held;
    });
}
SourceFingerprints heldBy(SourceFingerprints expected, const HeldContent &held) {
    if (expected.known(held.bytes))
        return expected;
    if (expected.content.empty())
        return {held.bytes, held.content, {}};
    expected.verified = held.bytes;
    return expected;
}

Error changedSince(const std::string &name) {
    return Error("%s has changed since it was corrected; remove it and add it again", name);
}
SourceApparentlyChanged apparentlyChanged(const std::string &name) {
    return SourceApparentlyChanged(
        Message("%s apparently changed since it was corrected, and must be corrected again", name));
}
void requireHeld(const PixelStore &store, Holding holding) {
    if (holding == Holding::ApparentlyChanged)
        throw apparentlyChanged(sourceName(store));
    if (holding == Holding::Other)
        throw changedSince(sourceName(store));
}

SourceFingerprints decodedFingerprints(const InputImage &image, const fs::path &path) {
    const auto &identity = *image.source_identity;
    std::lock_guard<std::mutex> lock(identity.mutex);
    if (identity.fingerprint.empty()) {
        if (identity.content.empty())
            identity.content = contentFingerprint(image.bgr);
        identity.fingerprint = readSteadily([&] {
            const auto stamp = sourceStamp(path);
            if (stamp == identity.stamp)
                return bytesAt(path, stamp);
            const auto current =
                decodedToCompare(path, identity.frame, image.automatic_quarter_turns);
            if (!current || current->source_frame_count != image.source_frame_count ||
                contentFingerprint(current->bgr) != identity.content)
                throw Error(
                    "source image changed since it was decoded; reopen it for a new analysis");
            return bytesAt(path, current->source_identity->stamp);
        });
    }
    return {identity.fingerprint, identity.content, identity.verified};
}

Error noLongerMatches(const std::string &name) {
    return Error("%s no longer matches its correction (its size or number of pages has "
                 "changed); remove it and add it again",
                 name);
}

void acceptDecoded(PixelStore &store, const InputImage &image) {
    const auto &identity = *image.source_identity;
    auto fingerprints = store.fingerprints;
    const auto layout = layoutOf(store);
    if (store.verified_at != identity.stamp) {
        const auto bytes = bytesAt(store.path, identity.stamp);
        auto content = contentFingerprint(image.bgr);
        if (!fingerprints.known(bytes) && fingerprints.content.empty()) {
            if (!layout.matches(image))
                throw apparentlyChanged(sourceName(store));
            fingerprints = heldBy(fingerprints, {Holding::Same, bytes, content, identity.stamp});
        } else if (!layout.matches(image))
            throw noLongerMatches(sourceName(store));
        else if (!fingerprints.known(bytes)) {
            if (content != fingerprints.content)
                throw changedSince(sourceName(store));
            fingerprints.verified = bytes;
        }
        fingerprints.content = std::move(content);
    } else if (!layout.matches(image))
        throw noLongerMatches(sourceName(store));
    else if (fingerprints.content.empty())
        fingerprints.content = contentFingerprint(image.bgr);
    {
        std::lock_guard<std::mutex> lock(store.fingerprints_mutex);
        store.fingerprints = fingerprints;
        store.verified_at = identity.stamp;
    }
    std::lock_guard<std::mutex> lock(identity.mutex);
    identity.fingerprint = fingerprints.bytes;
    identity.content = fingerprints.content;
    identity.verified = fingerprints.verified;
}

void decode(PixelStore &store) {
    auto image = readSteadily([&] {
        auto decoded = decodedToCompare(store.path, store.frame, store.quarter_turns);
        if (!decoded) {
            const auto held = heldContent(store.fingerprints, layoutOf(store), store.path,
                                          store.frame, store.quarter_turns);
            requireHeld(store, held.holding);
            decoded = readImage(store.path, store.frame, store.quarter_turns);
        }
        acceptDecoded(store, *decoded);
        return std::move(*decoded);
    });
    analysisImages(image.bgr, store.analysis_scale, store.analysis, store.gray);
    image.script = store.script;
    store.image = std::move(image);
    store.frame_count.reset();
    store.residency->setBytes(loadedBytes(store));
}

void verify(PixelStore &store) {
    if (store.verified_at && *store.verified_at == sourceStamp(store.path))
        return;
    const auto held = heldContent(store.fingerprints, layoutOf(store), store.path, store.frame,
                                  store.quarter_turns);
    requireHeld(store, held.holding);
    std::lock_guard<std::mutex> lock(store.fingerprints_mutex);
    store.fingerprints = heldBy(store.fingerprints, held);
    store.verified_at = held.stamp;
}

struct LoadedPixels {
    InputImage image;
    cv::Mat analysis, gray;
};
LoadedPixels load(PixelStore &store) {
    LoadedPixels loaded;
    bool decoded = false;
    {
        std::lock_guard<std::mutex> lock(store.mutex);
        if (store.image.bgr.empty()) {
            decode(store);
            decoded = true;
        }
        loaded = {store.image, store.analysis, store.gray};
    }
    auto &memory = PixelMemory::instance();
    memory.touch(store);
    if (decoded)
        memory.trim(&store);
    return loaded;
}
} // namespace

double analysisScale(cv::Size source, int analysis_size) {
    return std::min(1., double(analysis_size) / std::max(source.width, source.height));
}
cv::Size scaledAnalysisSize(cv::Size source, double scale) {
    return scale < 1 && !source.empty() ? cv::Size(std::max(1, cvRound(source.width * scale)),
                                                   std::max(1, cvRound(source.height * scale)))
                                        : source;
}
void analysisImages(const cv::Mat &source, double scale, cv::Mat &analysis, cv::Mat &gray) {
    if (scale < 1)
        cv::resize(source, analysis, scaledAnalysisSize(source.size(), scale), 0, 0,
                   cv::INTER_LANCZOS4);
    else
        analysis = source;
    cv::cvtColor(analysis, gray, cv::COLOR_BGR2GRAY);
}
bool bilevelPixels(const cv::Mat &source) {
    if (source.empty() || source.depth() != CV_8U ||
        (source.channels() != 1 && source.channels() != 3))
        return false;
    if (source.channels() == 1) {
        for (int y = 0; y < source.rows; ++y) {
            const auto *row = source.ptr<std::uint8_t>(y);
            for (int x = 0; x < source.cols; ++x)
                if (row[x] != 0 && row[x] != 255)
                    return false;
        }
        return true;
    }
    for (int y = 0; y < source.rows; ++y) {
        const auto *row = source.ptr<cv::Vec3b>(y);
        for (int x = 0; x < source.cols; ++x) {
            const auto &p = row[x];
            if (!((p[0] == 0 && p[1] == 0 && p[2] == 0) ||
                  (p[0] == 255 && p[1] == 255 && p[2] == 255)))
                return false;
        }
    }
    return true;
}

std::shared_ptr<PixelStore> lazyPixelStore(const LazySource &source) {
    auto store = std::make_shared<PixelStore>();
    store->path = source.path;
    store->frame = source.frame;
    store->quarter_turns = source.quarter_turns;
    store->script = source.script;
    store->source_size = source.size;
    store->analysis_scale = source.analysis_scale;
    store->fingerprints = source.fingerprints;
    store->frame_count = source.frame_count;
    PixelMemory::instance().add(store);
    return store;
}

std::optional<SourceFingerprints> sourceFingerprints(const Document &document) {
    if (document.pixel_store) {
        std::lock_guard<std::mutex> lock(document.pixel_store->fingerprints_mutex);
        return document.pixel_store->fingerprints;
    }
    if (document.image.source_identity)
        return decodedFingerprints(document.image, document.source_path);
    return std::nullopt;
}

void readDecodedFingerprints(const InputImage &image, const fs::path &path) {
    if (image.source_identity)
        (void)decodedFingerprints(image, path);
}

void checkOlderSource(const Document &document) {
    if (!document.pixel_store)
        return;
    auto &store = *document.pixel_store;
    std::lock_guard<std::mutex> lock(store.mutex);
    if (!store.fingerprints.content.empty())
        return;
    try {
        verify(store);
    } catch (const SourceApparentlyChanged &) {
        throw;
    } catch (const SourceChanged &) {
    } catch (const fs::filesystem_error &) {
    } catch (const Error &) {
    }
}
} // namespace detail

Message sourceApparentlyChangedWarning(const std::string &name) {
    return Message("Image apparently changed. Automatically recorrected.").about(name);
}

bool sourceMayApparentlyChange(const Document &document) {
    if (!document.pixel_store)
        return false;
    std::lock_guard<std::mutex> lock(document.pixel_store->fingerprints_mutex);
    return document.pixel_store->fingerprints.content.empty();
}

InputImage sourceImage(const Document &document) {
    if (!document.pixel_store)
        return document.image;
    return detail::load(*document.pixel_store).image;
}
cv::Mat analysisPixels(const Document &document) {
    if (!document.pixel_store)
        return document.analysis_bgr;
    return detail::load(*document.pixel_store).analysis;
}
cv::Mat grayPixels(const Document &document) {
    if (!document.pixel_store)
        return document.gray;
    return detail::load(*document.pixel_store).gray;
}
cv::Size sourceSize(const Document &document) {
    return document.pixel_store ? document.pixel_store->source_size : document.image.bgr.size();
}
cv::Size analysisSize(const Document &document) {
    if (document.pixel_store)
        return detail::scaledAnalysisSize(document.pixel_store->source_size,
                                          document.pixel_store->analysis_scale);
    return document.analysis_bgr.empty() ? document.gray.size() : document.analysis_bgr.size();
}
std::optional<double> focalPrior(const Document &document) {
    const auto &focal = document.image.metadata.focal_length;
    if (!focal)
        return std::nullopt;
    return *focal * document.analysis_scale;
}
std::optional<std::string> correctedFromFingerprint(const Document &document) {
    if (auto fingerprints = detail::sourceFingerprints(document))
        return std::move(fingerprints->bytes);
    return std::nullopt;
}
std::string fileContentsFingerprint(const std::filesystem::path &path) {
    return detail::fileFingerprint(path);
}
namespace {
int decodedQuarterTurns(const Document &document) {
    return document.pixel_store ? document.pixel_store->quarter_turns
                                : document.image.automatic_quarter_turns;
}
detail::SourceLayout decodedLayout(const Document &document) {
    if (document.pixel_store) {
        std::lock_guard<std::mutex> lock(document.pixel_store->mutex);
        return detail::layoutOf(*document.pixel_store);
    }
    return {document.image.bgr.size(), document.image.source_frame_count};
}
} // namespace
void verifyCorrectedSource(const Document &document) {
    if (document.pixel_store) {
        std::lock_guard<std::mutex> lock(document.pixel_store->mutex);
        detail::verify(*document.pixel_store);
        return;
    }
    if (!document.image.source_identity)
        return;
    const auto expected = detail::decodedFingerprints(document.image, document.source_path);
    const auto held =
        detail::heldContent(expected, decodedLayout(document), document.source_path,
                            document.source_frame, document.image.automatic_quarter_turns);
    if (held.holding != detail::Holding::Same)
        throw detail::changedSince(document.source_path.filename().u8string());
    const auto &identity = *document.image.source_identity;
    std::lock_guard<std::mutex> lock(identity.mutex);
    if (!expected.known(held.bytes))
        identity.verified = held.bytes;
}
bool holdsCorrection(const Document &document, const std::filesystem::path &path) {
    const auto expected = detail::sourceFingerprints(document);
    return !expected || detail::heldContent(*expected, decodedLayout(document), path,
                                            document.source_frame, decodedQuarterTurns(document))
                                .holding == detail::Holding::Same;
}
void relocateSource(Document &document, const std::filesystem::path &path) {
    document.source_path = path;
    if (document.pixel_store) {
        auto &store = *document.pixel_store;
        std::lock_guard<std::mutex> lock(store.mutex);
        store.path = path;
        std::lock_guard<std::mutex> fingerprints_lock(store.fingerprints_mutex);
        store.verified_at.reset();
    }
}
cv::Mat analysisPixelsIfLoaded(const Document &document) {
    if (!document.pixel_store)
        return document.analysis_bgr;
    auto &store = *document.pixel_store;
    std::unique_lock<std::mutex> lock(store.mutex, std::try_to_lock);
    return lock ? store.analysis : cv::Mat();
}

void releasePixels(Document &document) {
    if (document.pixel_store || document.image.bgr.empty() || document.analysis_bgr.empty() ||
        document.gray.empty())
        return;
    const auto source_size = document.image.bgr.size();
    if (!detail::isExistingFile(document.source_path) ||
        detail::scaledAnalysisSize(source_size, document.analysis_scale) != document.gray.size())
        return;
    if (!document.image.source_identity)
        return;
    auto fingerprints = detail::decodedFingerprints(document.image, document.source_path);
    const auto held =
        detail::heldContent(fingerprints, decodedLayout(document), document.source_path,
                            document.source_frame, document.image.automatic_quarter_turns);
    if (held.holding != detail::Holding::Same)
        throw Error("source image changed since it was decoded; reopen it for a new analysis");
    if (!fingerprints.known(held.bytes)) {
        fingerprints.verified = held.bytes;
        const auto &identity = *document.image.source_identity;
        std::lock_guard<std::mutex> lock(identity.mutex);
        identity.verified = held.bytes;
    }
    auto store = std::make_shared<detail::PixelStore>();
    store->path = document.source_path;
    store->frame = document.source_frame;
    store->quarter_turns = document.image.automatic_quarter_turns;
    store->script = document.image.script;
    store->source_size = source_size;
    store->analysis_scale = document.analysis_scale;
    store->fingerprints = std::move(fingerprints);
    store->verified_at = held.stamp;
    store->image = document.image;
    store->analysis = document.analysis_bgr;
    store->gray = document.gray;
    document.image.bgr = cv::Mat();
    document.image.pyramid.reset();
    document.analysis_bgr = cv::Mat();
    document.gray = cv::Mat();
    detail::forgetRenderCacheRasters(*document.render_cache);
    auto &memory = detail::PixelMemory::instance();
    memory.add(store);
    memory.touch(*store);
    document.pixel_store = std::move(store);
    memory.trim(document.pixel_store.get());
}

void setPixelMemoryBudget(std::size_t bytes) { detail::CacheMemory::instance().setBudget(bytes); }
void releaseIdlePixels() noexcept {
    try {
        detail::PixelMemory::instance().releaseIdle();
    } catch (...) {
    }
    detail::releaseUnheldGpuPhotograph();
}
} // namespace dewarper
