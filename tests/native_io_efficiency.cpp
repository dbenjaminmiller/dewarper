#include "dewarper/concurrency.hpp"
#include "dewarper/project_batch.hpp"
#include "../src/parallel.hpp"
#include "../src/tiff_work.hpp"
#include <oneapi/tbb/task_arena.h>
#include <tiffio.h>
#include <zstd.h>
#include <opencv2/imgcodecs.hpp>
#include <atomic>
#include <fstream>
#include <iostream>
#include <thread>

using namespace dewarper;
namespace fs = std::filesystem;
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::string bytes(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), {}};
}
void stack(const fs::path &path) {
#ifdef _WIN32
    TIFF *raw = TIFFOpenW(path.c_str(), "w");
#else
    TIFF *raw = TIFFOpen(path.c_str(), "w");
#endif
    require(raw != nullptr, "cannot create TIFF fixture");
    const std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(raw, TIFFClose);
    for (unsigned frame = 0; frame != 2; ++frame) {
        TIFFSetField(raw, TIFFTAG_IMAGEWIDTH, 257);
        TIFFSetField(raw, TIFFTAG_IMAGELENGTH, 259);
        TIFFSetField(raw, TIFFTAG_SAMPLESPERPIXEL, 3);
        TIFFSetField(raw, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(raw, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(raw, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
        TIFFSetField(raw, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
        TIFFSetField(raw, TIFFTAG_ROWSPERSTRIP, 16);
        TIFFSetField(raw, TIFFTAG_ORIENTATION, ORIENTATION_RIGHTTOP);
        std::vector<unsigned char> row(257 * 3);
        for (unsigned y = 0; y != 259; ++y) {
            for (unsigned x = 0; x != 257; ++x)
                for (unsigned channel = 0; channel != 3; ++channel)
                    row[3 * x + channel] =
                        static_cast<unsigned char>(x + 7 * y + 31 * channel + 53 * frame);
            require(TIFFWriteScanline(raw, row.data(), y, 0) >= 0, "cannot write TIFF fixture");
        }
        require(TIFFWriteDirectory(raw) == 1, "cannot finish TIFF fixture");
    }
}
void canceledEncodedRead(const fs::path &root) {
    const auto path = root / "canceled-large-input.bmp";
    cv::imwrite(path.string(), cv::Mat(32, 32, CV_8UC3, cv::Scalar::all(210)));
    fs::resize_file(path, std::size_t(32) << 20);
    int checks = 0;
    bool canceled = false;
    try {
        (void)readImage(path, 0, 0, nullptr, [&] {
            if (++checks == 5)
                throw OperationCancelled();
        });
    } catch (const OperationCancelled &) {
        canceled = true;
    }
    require(canceled && checks == 5, "encoded input did not cancel between read chunks");
    const auto decoded = readImage(path, 0, 0);
    require(decoded.bgr.size() == cv::Size(32, 32) &&
                decoded.bgr.at<cv::Vec3b>(0, 0) == cv::Vec3b(210, 210, 210),
            "canceled input poisoned a later decode");
}
void boundedTiffWork(const fs::path &root) {
    for (const int channels : {3, 4}) {
        for (const int width : {1, 31, 8000, maximum_export_side}) {
            const int strips = std::max(1, 8192 / (width * channels));
            const auto plan = detail::tiffWorkPlan(width, maximum_export_side, channels, strips, 8);
            require(plan.block_rows % strips == 0 && plan.in_flight >= 1 &&
                        6 * plan.block_bytes * plan.in_flight <= detail::tiff_queue_budget,
                    "TIFF work queue exceeded its byte budget or split a strip");
        }
        const cv::Size size(100000, 17);
        cv::Mat expected(size, CV_8UC(channels));
        cv::RNG random(43871);
        random.fill(expected, cv::RNG::UNIFORM, 0, 256);
        const auto path = root / (channels == 3 ? "wide-rgb.tif" : "wide-rgba.tif");
        int maximum_rows = 0;
        writeTiffRows(
            path, size, {},
            [&](int first, int count) {
                maximum_rows = std::max(maximum_rows, count);
                return expected.rowRange(first, first + count).clone();
            },
            channels);
        require(static_cast<std::size_t>(maximum_rows) * size.width * channels <=
                    (std::size_t(4) << 20),
                "wide output retained an unbounded 128-row work block");
        cv::Mat decoded(size, expected.type()), stored = expected.clone();
#ifdef _WIN32
        TIFF *raw = TIFFOpenW(path.c_str(), "r");
#else
        TIFF *raw = TIFFOpen(path.c_str(), "r");
#endif
        require(raw != nullptr, "cannot open wide TIFF output");
        const std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(raw, TIFFClose);
        for (int row = 0; row < size.height; ++row) {
            require(TIFFReadScanline(raw, decoded.ptr(row), row) >= 0,
                    "cannot read wide TIFF samples");
            auto *pixels = stored.ptr<unsigned char>(row);
            for (int x = 0; x < size.width; ++x)
                std::swap(pixels[x * channels], pixels[x * channels + 2]);
        }
        require(cv::norm(decoded, stored, cv::NORM_INF) == 0,
                "byte-bounded TIFF work changed decoded RGB/alpha pixels");
    }
    const auto path = root / "padded-first-frame.tif";
    const cv::Mat pixels(64, 64, CV_8UC3, cv::Scalar(21, 83, 157));
    writeTiff(path, pixels, {});
    fs::resize_file(path, std::size_t(32) << 20);
    const auto decoded = readImage(path, 0, 0);
    require(decoded.bgr.size() == pixels.size() && cv::norm(decoded.bgr, pixels, cv::NORM_INF) == 0,
            "file-backed first-frame TIFF decode changed pixels");
}
void projectReadBoundaries(const fs::path &root) {
    const auto write = [](const fs::path &path, const std::string &data) {
        std::ofstream file(path, std::ios::binary);
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
        require(static_cast<bool>(file), "cannot write project read fixture");
    };
    const auto compress = [](const std::string &text) {
        std::string result(ZSTD_compressBound(text.size()), '\0');
        const auto size = ZSTD_compress(result.data(), result.size(), text.data(), text.size(), 1);
        require(!ZSTD_isError(size), "cannot compress project read fixture");
        result.resize(size);
        return result;
    };
    const nlohmann::json expected = {{"a", std::string(65526, 'x') + u8"é𝄞\"\\"},
                                     {"b", std::string(65536 * 3, 'y')},
                                     {"c", {nullptr, true, -1.25, 17}}};
    const auto text = expected.dump();
    const auto plain = root / "plain-project.json";
    write(plain, text);
    require(readProjectJson(plain) == expected, "plain project JSON changed");
    const auto compressed = root / "framed-project.dewarper";
    const auto split = std::size_t(65536);
    const auto frames = compress(text.substr(0, split)) + compress(text.substr(split));
    write(compressed, frames);
    require(readProjectJson(compressed) == expected,
            "streamed project JSON lost a UTF-8, buffer or compressed-frame boundary");
    require(readProjectText(compressed, 65537) == text.substr(0, 65537),
            "bounded project text prefix changed while streaming JSON");
    for (const auto &invalid : {frames.substr(0, frames.size() - 1), frames + "garbage",
                                compress("{\"valid\":true}") + compress("x"),
                                compress("{\"valid\":true}") + compress(" ").substr(0, 5)}) {
        write(compressed, invalid);
        bool rejected = false;
        try {
            readProjectJson(compressed);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "streamed project accepted damaged data after valid JSON");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        const fs::path parent = argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path();
        fs::create_directories(parent);
        const auto root = uniqueOutputDirectory(parent / "io-efficiency");
        boundedTiffWork(root);
        canceledEncodedRead(root);
        const auto source = root / "stack.tif";
        stack(source);

        require(inspectImageSize(source) == cv::Size(257, 259) &&
                    inspectImageSize(source, 1) == cv::Size(257, 259),
                "TIFF metadata dimensions selected the wrong frame or applied orientation");
        const auto renamed_tiff = root / "misnamed-image.data";
        fs::copy_file(source, renamed_tiff);
        require(inspectImageSize(renamed_tiff, 1) == cv::Size(257, 259),
                "TIFF dimension inspection depended on its filename suffix");
        bool refused_frame = false;
        try {
            inspectImageSize(source, 2);
        } catch (const std::out_of_range &) {
            refused_frame = true;
        }
        require(refused_frame, "TIFF dimension inspection accepted a missing frame");
        const cv::Mat metadata_pixels(17, 23, CV_8UC3, cv::Scalar(120, 150, 180));
        for (const std::string suffix : {".png", ".jpg", ".bmp"}) {
            const auto path = root / fs::u8path(std::string(u8"dimensions-é-四季") + suffix);
            std::vector<unsigned char> encoded;
            require(cv::imencode(suffix, metadata_pixels, encoded),
                    "cannot encode metadata fixture");
            {
                std::ofstream file(path, std::ios::binary);
                file.write(reinterpret_cast<const char *>(encoded.data()), encoded.size());
            }
            require(inspectImageSize(path) == metadata_pixels.size(),
                    "metadata-only image dimensions or Unicode filename were lost");
            refused_frame = false;
            try {
                inspectImageSize(path, 1);
            } catch (const std::out_of_range &) {
                refused_frame = true;
            }
            require(refused_frame, "non-TIFF dimension inspection accepted another frame");
        }
        const auto inspection = inspectImageSource(source, false);
        require(inspection->info().frame_count == 2 &&
                    inspection->frames() == std::vector<std::size_t>({0, 1}),
                "import snapshot lost TIFF frames");
        PendingImage whole_file{source};
        whole_file.enabled = false;
        whole_file.applied_settings = SettingsDraft{};
        whole_file.applied_settings->pages = 2;
        whole_file.applied_settings->music = 1;
        whole_file.applied_settings->orientation = 1;
        whole_file.draft = *whole_file.applied_settings;
        whole_file.draft->height = "1.25";
        whole_file.crop_mode = 3;
        whole_file.automatic_crop_mode = 4;
        whole_file.extra_crop_margin = 17;
        whole_file.crop_background = "#102030";
        whole_file.export_geometry = ExportGeometry{0.75, 1.2, 1600, 1};
        std::vector<PendingImage> listed;
        for (const auto frame : inspection->frames()) {
            listed.push_back({source, frame, 2, true});
            listed.back().inspection = inspection;
        }
        for (const bool omit_first : {false, true}) {
            BatchProject pending;
            pending.pending_images.push_back(whole_file);
            auto unchanged = whole_file;
            unchanged.source = root / "already-inspected.tif";
            unchanged.inspected = true;
            unchanged.inspection = inspection;
            pending.pending_images.push_back(unchanged);
            auto unlisted = whole_file;
            unlisted.source = root / "not-inspected-yet.tif";
            pending.pending_images.push_back(unlisted);
            std::vector<PendingImage> frames(listed.begin() + (omit_first ? 1 : 0), listed.end());
            for (auto &frame : frames)
                frame.frame_count = frames.size();
            expandPendingImages(pending, frames);
            require(pending.pending_images.size() == frames.size() + 2,
                    "inspection changed the number of waiting source entries");
            for (std::size_t index = 0; index != frames.size(); ++index) {
                auto expected = whole_file;
                expected.frame = frames[index].frame;
                expected.frame_count = frames[index].frame_count;
                expected.inspected = true;
                const auto &expanded = pending.pending_images[index];
                require(pendingImageJson(expanded) == pendingImageJson(expected),
                        "expanded TIFF frame lost choices copied to the uninspected file");
                require(expanded.inspection == inspection,
                        "expanded TIFF frame lost its shared import snapshot");
            }
            require(pendingImageJson(pending.pending_images[frames.size()]) ==
                            pendingImageJson(unchanged) &&
                        pending.pending_images[frames.size()].inspection == inspection &&
                        pendingImageJson(pending.pending_images.back()) ==
                            pendingImageJson(unlisted),
                    "inspection changed an already inspected or unlisted source");
        }
        for (std::size_t frame = 0; frame != 2; ++frame) {
            const auto original = readImage(source, frame, 0);
            const auto reused = readImage(source, frame, 0, inspection.get());
            require(original.bgr.size() == reused.bgr.size() &&
                        cv::norm(original.bgr, reused.bgr, cv::NORM_INF) == 0,
                    "metadata reuse changed TIFF pixels");
            require(original.metadata.icc == reused.metadata.icc &&
                        original.metadata.x_dpi == reused.metadata.x_dpi &&
                        original.metadata.y_dpi == reused.metadata.y_dpi,
                    "metadata reuse changed image metadata");
        }
        fs::last_write_time(source, fs::last_write_time(source) + std::chrono::seconds(1));
        require(!inspection->matches(source),
                "stale import snapshot accepted changed source stamp");
        require(!readImage(source, 1, 0, inspection.get()).bgr.empty(),
                "stale metadata did not reinspect source");

        const cv::Mat pixels = readImage(source, 1, 0).bgr;
        writeTiff(root / "parallel.tif", pixels, {});
        tbb::task_arena(1).execute([&] { writeTiff(root / "caller-only.tif", pixels, {}); });
        require(bytes(root / "parallel.tif") == bytes(root / "caller-only.tif"),
                "caller-only encoder changed TIFF bytes");

        forEachConcurrently(12, 3, [&](std::size_t index) {
            const auto out = root / ("nested-" + std::to_string(index) + ".tif");
            writeTiffRows(out, {67, 513}, {}, [&](int first, int count) {
                cv::Mat block(count, 67, CV_8UC3);
                detail::parallelChunks(count, 1, [&](int begin, int end) {
                    for (int y = begin; y < end; ++y)
                        block.row(y).setTo(cv::Scalar(index, (first + y) % 256, 73));
                });
                return block;
            });
            const auto decoded = readImage(out, 0, 0);
            require(decoded.bgr.at<cv::Vec3b>(512, 12) == cv::Vec3b(index, 0, 73),
                    "nested codec scheduling changed output rows");
        });

        projectReadBoundaries(root);

        nlohmann::json original = {{"unicode", u8"score — étude"},
                                   {"data", std::string(3000000, 'x')},
                                   {"nested", {1, -0.0, 1.25, nullptr, false}}};
        const auto project = root / "streamed.dewarper";
        writeProjectJson(project, original);
        require(readProjectJson(project) == original, "streamed save changed JSON contents");
        const auto before = bytes(project);
        bool failed = false;
        try {
            writeProjectJson(project, nlohmann::json(std::string(1, char(0xff))));
        } catch (const nlohmann::json::type_error &) {
            failed = true;
        }
        require(failed && bytes(project) == before,
                "serialization failure replaced an existing project");
        for (const auto &entry : fs::directory_iterator(root))
            require(!entry.is_directory(), "failed save left an owned staging directory");
        std::cout << "bounded TIFF work, nested codec scheduling, import metadata parity and "
                     "bounded project streaming passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
