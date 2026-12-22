#include "../src/cache_memory.hpp"
#include "../src/render_cache.hpp"
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace dewarper::detail;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
struct Owner {
    bool busy = false;
    int evictions = 0;
    std::shared_ptr<CacheResidency> residency;
    static std::shared_ptr<Owner> make(std::size_t bytes) {
        auto owner = std::make_shared<Owner>();
        owner->residency = CacheResidency::track([weak = std::weak_ptr<Owner>(owner)] {
            const auto kept = weak.lock();
            if (!kept || kept->busy)
                return false;
            ++kept->evictions;
            kept->residency->setBytes(0);
            return true;
        });
        owner->residency->setBytes(bytes);
        return owner;
    }
};
bool waited(const std::atomic<int> &checks) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (checks.load() < 2 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return checks.load() >= 2;
}
void preparedIdentity() {
    dewarper::Document document;
    document.pages.resize(2);
    document.analysis_scale = 1;
    document.pages[0].evidence.emplace();
    auto &evidence = *document.pages[0].evidence;
    evidence.text_baselines = {{{1, 2}, {3, 4}}};
    evidence.page_edges["top"] = {{0, 0}, {10, 0}};
    evidence.physical_page_edges["bottom"] = {{0, 10}, {10, 10}};
    evidence.reference_boundary = "printed border";
    evidence.reference_lines.push_back({"rule", 0, {{1, 2}, {1, 8}}});
    const auto cache = makeDocumentRenderCache();
    auto previous = preparedPage(*cache, document, 0);
    require(preparedPage(*cache, document, 0) == previous,
            "unchanged typed evidence missed its prepared geometry cache");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    document.pages[0].model.diagnostics["ratio"] = nan;
    document.assessment = {{"share", nan}};
    evidence.text_baselines[0][1].y = nan;
    const auto with_nan = preparedPage(*cache, document, 0);
    require(with_nan != previous, "a NaN added to the inputs reused the entry without it");
    require(preparedPage(*cache, document, 0) == with_nan,
            "an entry whose inputs hold a NaN was not found again");
    previous = with_nan;
    const auto changed = [&] {
        const auto current = preparedPage(*cache, document, 0);
        require(current != previous, "changed evidence reused stale prepared geometry");
        previous = current;
        require(preparedPage(*cache, document, 0) == previous,
                "updated evidence did not remain reusable");
    };
    evidence.text_baselines[0][0].x += 1;
    changed();
    evidence.page_edges["top"][0].y += 1;
    changed();
    evidence.physical_page_edges["bottom"][0].y += 1;
    changed();
    evidence.reference_boundary = "paper edges";
    changed();
    evidence.reference_lines[0].name = "changed";
    changed();
    evidence.reference_lines[0].orientation = 1;
    changed();
    evidence.reference_lines[0].points[0].x += 1;
    changed();
    document.pages[1].model.diagnostics["neighbor"] = true;
    changed();
    document.assessment = {{"reason", "blank"}};
    changed();
    document.pages[1].model.curvature += .01;
    changed();
    document.pages[0].evidence.reset();
    changed();
}

void layerGeometryAccounting() {
    PreparedRenderPage page;
    page.residency = CacheResidency::track([] { return false; });
    auto layers = std::make_shared<dewarper::LayerMeasurements>();
    layers->labels = cv::Mat(20, 30, CV_8U, cv::Scalar(2));
    layers->printed = cv::Mat::zeros(20, 30, CV_8U);
    layers->handwriting = cv::Mat::zeros(20, 30, CV_8U);
    layers->ambiguous_print = cv::Mat::zeros(20, 30, CV_8U);
    layers->crop_reference_outline.assign(4, cv::Point(1, 2));
    layers->outline.reserve(11);
    layers->tight_outline.reserve(13);
    page.layers = layers;
    updateRenderMemory(page);
    const std::size_t expected =
        4 * 20 * 30 + (layers->outline.capacity() + layers->tight_outline.capacity() +
                       layers->crop_reference_outline.capacity()) *
                          sizeof(cv::Point);
    require(page.residency->bytes() == expected,
            "Layer cache accounting omitted retained outline storage");
    auto geometry = std::make_shared<PhysicalCropGeometry>();
    geometry->flat.reserve(23);
    page.layer_physical_geometry = geometry;
    page.interior_crop = std::make_shared<InteriorCrop>();
    updateRenderMemory(page);
    require(page.residency->bytes() == expected + sizeof(PhysicalCropGeometry) +
                                           geometry->flat.capacity() * sizeof(cv::Point2d) +
                                           sizeof(InteriorCrop),
            "Layer crop geometry and interior search result were not accounted");
    page.layers.reset();
    page.layer_physical_geometry.reset();
    page.interior_crop.reset();
    updateRenderMemory(page);
    require(page.residency->bytes() == 0, "Evicted layer geometry retained cache accounting");
}

void retainedPhysicalEvidence() {
    dewarper::Document document;
    document.pages.resize(1);
    const auto page = preparedPage(*document.render_cache, document, 0);
    const auto projection = page->projection_bytes;
    require(projection > 0 && page->residency->bytes() == projection,
            "The projection a page revision keeps was unaccounted");
    document.pages[0].model.diagnostics["notes"] = std::string(100000, 'x');
    require(preparedPage(*document.render_cache, document, 0)->projection_bytes >=
                projection + 100000,
            "The diagnostics a page's projection keeps were unaccounted");
    document.pages[0].model.diagnostics.erase("notes");
    require(preparedPage(*document.render_cache, document, 0) == page,
            "The page revision was not found again");
    auto paper = cachedMeasurement(*page, page->paper, [] {
        dewarper::PaperOutline result;
        result.observed_mask = cv::Mat(20, 30, CV_8U, cv::Scalar(255));
        result.boundary = {{0, 0}, {29, 0}, {29, 19}, {0, 19}};
        return result;
    });
    const auto expected =
        projection + std::size_t(600) + paper->boundary.capacity() * sizeof(cv::Point2d);
    require(page->residency->bytes() == expected,
            "Observed physical-paper pixels were unaccounted");
    auto &memory = CacheMemory::instance();
    memory.setBudget(0);
    require(page->paper && page->residency->bytes() == expected,
            "Pinned physical evidence was evicted during layer measurement");
    paper.reset();
    memory.trim();
    require(!page->paper && page->residency->bytes() == projection,
            "Unused physical-paper evidence could not be evicted");
    memory.setBudget(std::size_t(2) << 30);
}

void retainedCropGeometry() {
    dewarper::Document document;
    document.pages.resize(1);
    const auto page = preparedPage(*document.render_cache, document, 0);
    auto geometry = cachedMeasurement(*page, page->layer_physical_geometry, [] {
        PhysicalCropGeometry result;
        result.flat = {{0, 0}, {100, 0}, {100, 100}, {0, 100}};
        return result;
    });
    auto tight_geometry = cachedMeasurement(*page, page->layer_tight_geometry, [] {
        PhysicalCropGeometry result;
        result.flat = {{1, 1}, {99, 1}, {99, 99}, {1, 99}};
        return result;
    });
    auto interior = cachedMeasurement(*page, page->interior_crop, [] { return InteriorCrop{}; });
    auto &memory = CacheMemory::instance();
    memory.setBudget(0);
    require(page->layer_physical_geometry && page->interior_crop && page->residency->bytes() > 0,
            "An active crop measurement was discarded during memory pressure");
    geometry.reset();
    memory.trim();
    require(page->interior_crop && page->residency->bytes() > 0,
            "An active interior crop result was discarded during memory pressure");
    interior.reset();
    memory.trim();
    require(page->layer_tight_geometry && page->residency->bytes() > 0,
            "An active Tight support geometry was evicted");
    tight_geometry.reset();
    memory.trim();
    require(!page->layer_tight_geometry && !page->physical_geometry &&
                !page->layer_physical_geometry && !page->interior_crop &&
                page->residency->bytes() == page->projection_bytes,
            "Unused geometry and interior crop allocations could not be evicted");
    memory.setBudget(std::size_t(2) << 30);
}

void retainedContentMeasurements() {
    dewarper::Document document;
    document.pages.resize(1);
    const auto page = preparedPage(*document.render_cache, document, 0);
    auto geometry =
        cachedMeasurement(*page, page->canvas_geometry, [] { return CanvasGeometry{}; });
    auto content = cachedMeasurement(*page, page->content, [] {
        PreparedContentCrop result;
        result.content.boundary.reserve(7);
        return result;
    });
    auto layer_content =
        cachedMeasurement(*page, page->layer_content[1], [] { return PreparedContentCrop{}; });
    require(page->residency->bytes() ==
                page->projection_bytes + sizeof(CanvasGeometry) + 2 * sizeof(PreparedContentCrop) +
                    content->content.boundary.capacity() * sizeof(cv::Point2d),
            "The canvas geometry or a content measurement was unaccounted");
    auto &memory = CacheMemory::instance();
    memory.setBudget(0);
    require(page->canvas_geometry && page->content && page->layer_content[1],
            "An active content measurement was discarded during memory pressure");
    geometry.reset();
    content.reset();
    layer_content.reset();
    memory.trim();
    require(!page->canvas_geometry && !page->content && !page->layer_content[0] &&
                !page->layer_content[1] && page->residency->bytes() == page->projection_bytes,
            "Unused content measurements could not be evicted");
    memory.setBudget(std::size_t(2) << 30);
}

void sharedLayers() {
    PreparedRenderPage page;
    page.residency = CacheResidency::track([] { return false; });
    std::promise<void> started, release;
    auto released = release.get_future();
    std::atomic<int> computations{0}, follower_checks{0}, cancelled_checks{0};
    std::atomic<bool> stop{false};
    const auto compute = [&] {
        ++computations;
        started.set_value();
        released.wait();
        return dewarper::LayerMeasurements{};
    };
    auto producer = std::async(std::launch::async, [&] { return cachedLayers(page, {}, compute); });
    started.get_future().wait();
    dewarper::PipelineCallbacks follower_callbacks, cancelled_callbacks;
    follower_callbacks.cancelled = [&] {
        ++follower_checks;
        return false;
    };
    cancelled_callbacks.cancelled = [&] {
        ++cancelled_checks;
        return stop.load();
    };
    auto follower = std::async(std::launch::async,
                               [&] { return cachedLayers(page, follower_callbacks, compute); });
    auto cancelled = std::async(std::launch::async, [&] {
        try {
            (void)cachedLayers(page, cancelled_callbacks, compute);
            return false;
        } catch (const dewarper::OperationCancelled &) {
            return true;
        }
    });
    const bool followers_waited = waited(follower_checks) && waited(cancelled_checks);
    stop = true;
    const bool cancelled_early =
        cancelled.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    release.set_value();
    const auto produced = producer.get();
    const auto shared = follower.get();
    const bool was_cancelled = cancelled.get();
    require(followers_waited && cancelled_early && was_cancelled && computations == 1 &&
                produced == shared && shared == page.layers,
            "layer followers duplicated work or cancellation stopped their shared producer");
}

void failedLayerProducer() {
    PreparedRenderPage page;
    page.residency = CacheResidency::track([] { return false; });
    std::promise<void> started, release;
    auto released = release.get_future();
    std::atomic<int> follower_checks{0}, retries{0};
    auto producer = std::async(std::launch::async, [&] {
        try {
            (void)cachedLayers(page, {}, [&]() -> dewarper::LayerMeasurements {
                started.set_value();
                released.wait();
                throw std::runtime_error("failed layer measurement");
            });
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    });
    started.get_future().wait();
    dewarper::PipelineCallbacks callbacks;
    callbacks.cancelled = [&] {
        ++follower_checks;
        return false;
    };
    auto follower = std::async(std::launch::async, [&] {
        return cachedLayers(page, callbacks, [&] {
            ++retries;
            return dewarper::LayerMeasurements{};
        });
    });
    const bool follower_waited = waited(follower_checks);
    release.set_value();
    const bool failed = producer.get();
    const auto recovered = follower.get();
    require(follower_waited && failed && retries == 1 && recovered && recovered == page.layers,
            "failed layer producer left followers blocked or prevented retry");
}

void sharedMeasurement() {
    PreparedRenderPage page;
    page.residency = CacheResidency::track([] { return false; });
    std::promise<void> started, release;
    auto released = release.get_future();
    std::atomic<int> computations{0}, follower_checks{0}, cancelled_checks{0};
    std::atomic<bool> stop{false};
    const auto compute = [&] {
        ++computations;
        started.set_value();
        released.wait();
        return InteriorCrop{};
    };
    auto producer = std::async(
        std::launch::async, [&] { return cachedMeasurement(page, page.interior_crop, compute); });
    started.get_future().wait();
    dewarper::PipelineCallbacks follower_callbacks, cancelled_callbacks;
    follower_callbacks.cancelled = [&] {
        ++follower_checks;
        return false;
    };
    cancelled_callbacks.cancelled = [&] {
        ++cancelled_checks;
        return stop.load();
    };
    auto follower = std::async(std::launch::async, [&] {
        return cachedMeasurement(page, page.interior_crop, compute, follower_callbacks);
    });
    auto cancelled = std::async(std::launch::async, [&] {
        try {
            (void)cachedMeasurement(page, page.interior_crop, compute, cancelled_callbacks);
            return false;
        } catch (const dewarper::OperationCancelled &) {
            return true;
        }
    });
    const bool followers_waited = waited(follower_checks) && waited(cancelled_checks);
    stop = true;
    const bool cancelled_early =
        cancelled.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    const bool prefetch_returned =
        std::async(std::launch::async, [&] {
            prefetchMeasurement(page, page.interior_crop, compute);
        }).wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    release.set_value();
    const auto produced = producer.get();
    const auto shared = follower.get();
    const bool was_cancelled = cancelled.get();
    require(followers_waited && cancelled_early && was_cancelled && prefetch_returned &&
                computations == 1 && produced == shared && shared == page.interior_crop,
            "measurement followers duplicated work or cancellation stopped their shared producer");
    prefetchMeasurement(page, page.interior_crop, compute);
    require(computations == 1 && cachedMeasurement(page, page.interior_crop, compute) == produced,
            "a filled measurement slot was computed again");
}

void cancelledCanvasWait() {
    dewarper::InputImage image;
    image.bgr = cv::Mat(300, 200, CV_8UC3, cv::Scalar::all(255));
    auto document = dewarper::openDocument(std::move(image), "blank.png");
    document.pages[0].model.diagnostics["mode"] = "document";
    const auto page = preparedPage(*document.render_cache, document, 0);
    std::promise<void> started, release;
    auto released = release.get_future();
    auto producer = std::async(std::launch::async, [&] {
        return cachedMeasurement(*page, page->canvas_geometry, [&] {
            started.set_value();
            released.wait();
            return measureCanvasGeometry(*page->projection, dewarper::sourceSize(document),
                                         document.analysis_scale);
        });
    });
    started.get_future().wait();
    std::atomic<int> checks{0};
    dewarper::PipelineCallbacks callbacks;
    callbacks.cancelled = [&] { return checks++ > 0; };
    auto follower = std::async(std::launch::async, [&] {
        try {
            (void)dewarper::planCanvas(document, 0, {}, callbacks);
            return false;
        } catch (const dewarper::OperationCancelled &) {
            return true;
        }
    });
    const bool cancelled_early =
        follower.wait_for(std::chrono::seconds(3)) == std::future_status::ready;
    release.set_value();
    const auto produced = producer.get();
    require(cancelled_early && follower.get() && produced == page->canvas_geometry,
            "a canvas waiting for another thread's geometry was not cancelled");
}

void failedMeasurementProducer() {
    PreparedRenderPage page;
    page.residency = CacheResidency::track([] { return false; });
    std::promise<void> started, release;
    auto released = release.get_future();
    std::atomic<int> follower_checks{0}, retries{0};
    auto producer = std::async(std::launch::async, [&] {
        try {
            (void)cachedMeasurement(page, page.interior_crop, [&]() -> InteriorCrop {
                started.set_value();
                released.wait();
                throw std::runtime_error("failed measurement");
            });
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    });
    started.get_future().wait();
    dewarper::PipelineCallbacks callbacks;
    callbacks.cancelled = [&] {
        ++follower_checks;
        return false;
    };
    auto follower = std::async(std::launch::async, [&] {
        return cachedMeasurement(
            page, page.interior_crop,
            [&] {
                ++retries;
                return InteriorCrop{};
            },
            callbacks);
    });
    const bool follower_waited = waited(follower_checks);
    release.set_value();
    const bool failed = producer.get();
    const auto recovered = follower.get();
    require(follower_waited && failed && retries == 1 && recovered &&
                recovered == page.interior_crop,
            "failed measurement producer left followers blocked or prevented retry");
    prefetchMeasurement(page, page.classic_interior_crop,
                        []() -> InteriorCrop { throw dewarper::OperationCancelled(); });
    require(!page.classic_interior_crop && page.computing.empty(),
            "a failed prefetch published a measurement or left it marked as computed");
    int computed = 0;
    prefetchMeasurement(page, page.classic_interior_crop, [&] {
        ++computed;
        return InteriorCrop{};
    });
    const auto prefetched = page.classic_interior_crop;
    require(prefetched && computed == 1 &&
                cachedMeasurement(page, page.classic_interior_crop,
                                  [&] {
                                      ++computed;
                                      return InteriorCrop{};
                                  }) == prefetched &&
                computed == 1,
            "a prefetched measurement was not the one read");
}
} // namespace
int main() {
    try {
        auto &memory = CacheMemory::instance();
        memory.setBudget(1000);
        auto oldest = Owner::make(80), used = Owner::make(80), newest = Owner::make(80);
        oldest->residency->touch();
        memory.setBudget(160);
        require(used->evictions == 1 && !oldest->evictions && !newest->evictions,
                "eviction did not follow the stable recency snapshot");
        require(memory.retainedBytes() == 160, "aggregate accounting omitted a cache");
        oldest->busy = newest->busy = true;
        memory.setBudget(0);
        require(memory.retainedBytes() == 160, "a busy cache was evicted");
        oldest->busy = newest->busy = false;
        memory.trim(oldest->residency.get());
        require(oldest->residency->bytes() == 80 && !newest->residency->bytes(),
                "the currently requested cache was evicted");
        require(used->evictions == 1, "an empty cache was evicted twice");
        used->residency->setBytes(80);
        memory.trim(oldest->residency.get());
        require(used->evictions == 2 && memory.retainedBytes() == 80,
                "a refilled cache was missing from the next snapshot");
        used.reset();
        newest.reset();
        oldest.reset();
        for (int i = 0; i < 100; ++i)
            (void)Owner::make(100);
        require(memory.retainedBytes() == 0, "expired cache owners retain accounted memory");
        memory.setBudget(std::size_t(2) << 30);
        preparedIdentity();
        layerGeometryAccounting();
        retainedCropGeometry();
        retainedContentMeasurements();
        retainedPhysicalEvidence();
        sharedLayers();
        failedLayerProducer();
        sharedMeasurement();
        failedMeasurementProducer();
        cancelledCanvasWait();
        std::cout << "Aggregate cache checks passed.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
