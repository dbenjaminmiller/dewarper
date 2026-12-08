#include "../src/gpu_analysis.hpp"
#include "../src/gpu_device.hpp"
#include "dewarper/pipeline.hpp"
#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}

fs::path testWorkRoot(const char *program) {
    if (const char *configured = std::getenv("DEWARPER_TEST_WORK"); configured && *configured)
        return fs::u8path(configured);
    return fs::absolute(fs::u8path(program)).parent_path() / "checks";
}

double compared = 0, one_level = 0, more_levels = 0, largest_difference = 0;
bool fixed_point = false;

void compare(const std::string &name, const cv::Mat &cpu, const cv::Mat &gpu,
             bool painted = false) {
    require(cpu.size() == gpu.size() && cpu.type() == gpu.type(),
            name + ": the GPU's render has another size or type");
    cv::Mat difference;
    cv::absdiff(cpu, gpu, difference);
    difference = difference.reshape(1);
    double largest = 0;
    cv::minMaxLoc(difference, nullptr, &largest);
    const double differing = cv::countNonZero(difference), more = cv::countNonZero(difference > 1),
                 total = difference.total();
    compared += total;
    one_level += differing - more;
    more_levels += more;
    largest_difference = std::max(largest_difference, largest);
    std::cout << "  " << name << ": " << cpu.cols << "x" << cpu.rows << ", " << std::fixed
              << std::setprecision(3) << 100. * differing / total << "% of samples differ";
    if (largest > 0)
        std::cout << ", by at most " << int(largest) << (largest > 1 ? " levels (" : " level")
                  << (largest > 1 ? std::to_string(int(more)) + " samples by more than one)" : "");
    std::cout << "\n";
    require(largest <= (fixed_point ? 32
                        : painted   ? 2
                                    : 1) &&
                more <= total * 1e-6,
            name + ": the GPU's render is further from the CPU's than rounding explains");
}

void comparePreviews(const std::string &name, const Document &document, std::size_t page,
                     RenderOptions options, cv::Size maximum = {1400, 1700}) {
    const bool painted = !options.crop.empty() && options.crop_background != "transparent" &&
                         options.crop_background != "photographed";
    options.gpu = false;
    const auto cpu = renderPreview(document, page, options, maximum);
    options.gpu = true;
    const auto gpu = renderPreview(document, page, options, maximum);
    compare(name, cpu.bgr, gpu.bgr, painted);
    require(cpu.alpha.empty() == gpu.alpha.empty(), name + ": the alpha channel differs");
    if (!cpu.alpha.empty())
        compare(name + " (alpha)", cpu.alpha, gpu.alpha);
}

cv::Mat tiffSamples(const fs::path &path) {
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(TIFFOpen(path.u8string().c_str(), "r"),
                                                     TIFFClose);
    require(bool(tiff), "cannot read " + path.u8string());
    uint32_t width = 0, height = 0;
    uint16_t channels = 0, bits = 0;
    TIFFGetField(tiff.get(), TIFFTAG_IMAGEWIDTH, &width);
    TIFFGetField(tiff.get(), TIFFTAG_IMAGELENGTH, &height);
    TIFFGetField(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, &channels);
    TIFFGetField(tiff.get(), TIFFTAG_BITSPERSAMPLE, &bits);
    require(bits == 8 && (channels == 3 || channels == 4), path.u8string() + " is not 8-bit RGB");
    cv::Mat samples(static_cast<int>(height), static_cast<int>(width), CV_8UC(channels));
    for (uint32_t row = 0; row < height; ++row)
        require(TIFFReadScanline(tiff.get(), samples.ptr(static_cast<int>(row)), row, 0) >= 0,
                "cannot read " + path.u8string());
    return samples;
}

RenderOptions crop(const std::string &mode, const std::string &background) {
    RenderOptions options;
    options.crop = mode;
    options.crop_background = background;
    return options;
}

#if DEWARPER_GPU

bool same(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() &&
           (a.empty() || cv::norm(a, b, cv::NORM_INF) == 0);
}
bool startsWith(const std::string &text, const std::string &start) {
    return text.compare(0, start.size(), start) == 0;
}

std::vector<std::string> notes;
PipelineCallbacks noting() {
    PipelineCallbacks callbacks;
    callbacks.note = [](const Message &note) { notes.push_back(note.english()); };
    return callbacks;
}
std::vector<std::string> cpuRender(const std::string &name, const Document &document) {
    RenderOptions options;
    const auto cpu = renderPreview(document, 0, options, {100000, 100000});
    options.gpu = true;
    notes.clear();
    const auto gpu = renderPreview(document, 0, options, {100000, 100000}, noting());
    require(same(cpu.bgr, gpu.bgr), name + ": the render is not the CPU's");
    std::cout << "  " << name << ": the CPU's render, " << cpu.bgr.cols << "x" << cpu.bgr.rows
              << (notes.empty() ? "" : "; noted: " + notes.front()) << "\n";
    return notes;
}
void gpuRendersAgain(const std::string &name, const Document &document) {
    RenderOptions options;
    options.gpu = true;
    notes.clear();
    (void)renderPreview(document, 0, options, {100000, 100000}, noting());
    require(gpuStatus().available && notes.empty(), name + ": the GPU does not render again");
}

void cpuAnalysis(const std::string &name, const cv::Mat &image) {
    constexpr double sigma = 12;
    const auto element = cv::getStructuringElement(cv::MORPH_ELLIPSE, {31, 31});
    cv::Mat blurred, opened, found;
    cv::GaussianBlur(image, blurred, {}, sigma, sigma, cv::BORDER_REFLECT_101);
    cv::morphologyEx(image, opened, cv::MORPH_OPEN, element);
    require(!detail::gpu::gaussianBlur(image, found, {}, sigma, sigma, cv::BORDER_REFLECT_101) &&
                found.empty(),
            name + ": the GPU blurred");
    require(!detail::gpu::morphology(image, found, cv::MORPH_OPEN, element) && found.empty(),
            name + ": the GPU opened");
    setGpuAnalysis(true);
    detail::gaussianBlur(image, found, {}, sigma, sigma, cv::BORDER_REFLECT_101);
    require(same(blurred, found), name + ": the analysis's blur is not OpenCV's");
    detail::morphologyEx(image, found, cv::MORPH_OPEN, element);
    require(same(opened, found), name + ": the analysis's opening is not OpenCV's");
    setGpuAnalysis(false);
    std::cout << "  " << name << ": the CPU's blur and opening, " << image.cols << "x" << image.rows
              << "\n";
}
cv::Mat randomImage(cv::Size size) {
    cv::Mat image(size, CV_8UC1);
    cv::randu(image, 0, 256);
    return image;
}

template <class Change> void changeDevice(Change change) {
    detail::withGpuDevice([&](const detail::GpuDevice &device) {
        change(const_cast<detail::WebGpu &>(device.api), device);
    });
}
decltype(&wgpuDeviceCreateBuffer) make_buffer = nullptr;
std::uint64_t over_limit = 0;
WGPUBuffer bufferOverLimit(WGPUDevice device, const WGPUBufferDescriptor *descriptor) {
    auto asked = *descriptor;
    if (asked.size >= (1 << 20))
        asked.size = over_limit;
    return make_buffer(device, &asked);
}
decltype(&wgpuCommandEncoderCopyBufferToBuffer) copy_buffer = nullptr;
void copyOutOfRange(WGPUCommandEncoder encoder, WGPUBuffer from, std::uint64_t from_offset,
                    WGPUBuffer to, std::uint64_t to_offset, std::uint64_t bytes) {
    copy_buffer(encoder, from, from_offset, to, to_offset, bytes + (1 << 20));
}

void checkFailures(const fs::path &work, const fs::path &output) {
    const auto document = openDocument(work / "synthetic/flat_perspective/input.tif");
    std::cout << "GPU failures, the work left to the CPU:\n";
    Message why;
    const bool analysis = detail::gpu::available(&why);
    if (!analysis)
        std::cout << "  (the analysis's checks skipped: " << why.english() << ")\n";

    std::uint32_t max_groups = 0;
    changeDevice(
        [&](detail::WebGpu &, const detail::GpuDevice &device) { max_groups = device.max_groups; });
    if (max_groups >= (1u << 22))
        std::cout << "  (a dispatch beyond the device's limits skipped: it takes " << max_groups
                  << " workgroups)\n";
    else if (analysis)
        cpuAnalysis("a dispatch beyond the device's limits",
                    randomImage({128, static_cast<int>(max_groups) + 1}));

    changeDevice([](detail::WebGpu &api, const detail::GpuDevice &device) {
        over_limit = (device.max_buffer / 4 + 1) * 4;
        make_buffer = api.DeviceCreateBuffer;
        api.DeviceCreateBuffer = bufferOverLimit;
    });
    auto noted = cpuRender("buffers beyond the device's limits", document);
    require(noted.size() == 1 && startsWith(noted[0], "The GPU could not render (the GPU could "
                                                      "not hold "),
            "buffers beyond the device's limits: not noted");
    if (analysis)
        cpuAnalysis("buffers beyond the device's limits", randomImage({3000, 4000}));
    changeDevice([](detail::WebGpu &api, const detail::GpuDevice &) {
        api.DeviceCreateBuffer = make_buffer;
    });
    gpuRendersAgain("buffers beyond the device's limits", document);

    changeDevice([](detail::WebGpu &api, const detail::GpuDevice &) {
        copy_buffer = api.CommandEncoderCopyBufferToBuffer;
        api.CommandEncoderCopyBufferToBuffer = copyOutOfRange;
    });
    noted = cpuRender("a copy out of range", document);
    require(noted.size() == 1 && startsWith(noted[0], "The GPU could not render (the GPU "
                                                      "reported: "),
            "a copy out of range: not noted");
    if (analysis)
        cpuAnalysis("a copy out of range", randomImage({3000, 4000}));
    changeDevice([](detail::WebGpu &api, const detail::GpuDevice &) {
        api.CommandEncoderCopyBufferToBuffer = copy_buffer;
    });
    gpuRendersAgain("a copy out of range", document);

    const auto canvas = planCanvas(document, 0, {});
    const auto projection = detail::preparedProjection(document, 0);
    detail::GpuRender prepared(sourceImage(document).bgr, *projection, document.analysis_scale,
                               canvas);
    changeDevice([](detail::WebGpu &, const detail::GpuDevice &device) {
        wgpuDeviceDestroy(device.device);
    });
    noted = cpuRender("the device lost", document);
    require(noted.size() == 1 &&
                startsWith(noted[0], "GPU acceleration is unavailable (the GPU was lost"),
            "the device lost: the loss not noted");
    noted = cpuRender("the device lost, the next render", document);
    require(noted.empty(), "the device lost: the loss noted again");
    const auto status = gpuStatus();
    require(!status.available && startsWith(status.description.english(), "the GPU was lost"),
            "the device lost: the GPU still serves");
    bool lost = false;
    try {
        (void)prepared.rows(0, prepared.passRows());
    } catch (const detail::GpuUnavailable &problem) {
        lost = problem.lasting;
    }
    require(lost, "the device lost: a render prepared before it did not find the loss");
    RenderOptions options;
    const auto cpu_files = exportDocument(document, output / "lost-cpu.tif", options);
    options.gpu = true;
    notes.clear();
    const auto gpu_files = exportDocument(document, output / "lost-gpu.tif", options, {}, noting());
    require(cpu_files.size() == gpu_files.size() && notes.empty(),
            "the device lost: the export differs");
    for (std::size_t i = 0; i < cpu_files.size(); ++i)
        require(same(tiffSamples(cpu_files[i].output), tiffSamples(gpu_files[i].output)),
                "the device lost: the export is not the CPU's");
    std::cout << "  the device lost: the CPU's export; " << status.description.english() << "\n";
    if (analysis)
        cpuAnalysis("the device lost", randomImage({3000, 4000}));
}
#endif
} // namespace

int main(int, char **argv) {
    try {
        const auto status = gpuStatus();
        if (!status.available) {
            std::cout << "No GPU renders here (" << status.description.english() << "): skipped.\n";
            return 77;
        }
        fixed_point = detail::gpuResampling() == detail::GpuResampling::FixedPoint;
        std::cout << "GPU: " << status.description.english() << "; resampling as OpenCV "
                  << (fixed_point ? "4 does (fixed point)"
                      : detail::gpuResampling() == detail::GpuResampling::Half
                          ? "5 does with half-precision SIMD"
                          : "5 does (32-bit floats)")
                  << "\n";
        const auto work = testWorkRoot(argv[0]);
        const auto output = work / "gpu";
        fs::create_directories(output);
        const std::vector<std::string> fixtures{
            "synthetic/flat_perspective/input.tif", "synthetic/convex_indented/input.tif",
            "synthetic/concave_cropped/input.tif", "facing/both_full/input.tif"};
        for (const auto &fixture : fixtures) {
            const auto path = work / fixture;
            require(fs::exists(path), "generate the fixtures (tests/make_physical_fixtures.py, "
                                      "tests/make_facing_fixtures.py) before the GPU check");
            const auto document = openDocument(path);
            const auto folder = fs::u8path(fixture).parent_path().filename().u8string();
            std::cout << folder << ":\n";
            for (std::size_t page = 0; page < document.pages.size(); ++page) {
                const auto label = folder + (document.pages.size() > 1 ? page ? " B" : " A" : "");
                comparePreviews(label + " preview", document, page, {});
                comparePreviews(label + " full resolution", document, page, {}, {100000, 100000});
                for (const auto *mode : {"tight", "loose", "content-layer"})
                    for (const auto *background :
                         {"transparent", "paper", "white", "#3060c0", "photographed"})
                        comparePreviews(label + " " + mode + " crop, " + background, document, page,
                                        crop(mode, background));
                for (const auto *background : {"transparent", "paper"}) {
                    auto box = crop("content", background);
                    box.extra_crop_margin = 7;
                    comparePreviews(label + " content box, " + background + " margin 7", document,
                                    page, box);
                }
                for (int turns = 1; turns < 4; ++turns) {
                    auto options = crop("tight", "transparent");
                    options.quarter_turns = turns;
                    options.extra_crop_margin = 7;
                    comparePreviews(label + " turned " + std::to_string(turns * 90) +
                                        " degrees, margin 7",
                                    document, page, options);
                }
                RenderOptions sized;
                sized.scale = .63;
                sized.height = 1.17;
                comparePreviews(label + " scale .63, height 1.17", document, page, sized,
                                {100000, 100000});
                sized.width = 777;
                comparePreviews(label + " width 777", document, page, sized, {100000, 100000});
                auto diagnostic = crop("loose", "transparent");
                diagnostic.diagnostic = true;
                comparePreviews(label + " diagnostic image, cropped", document, page, diagnostic);
            }

            for (const auto &options :
                 {RenderOptions{}, crop("tight", "transparent"), crop("content-layer", "paper")}) {
                const auto name = folder + " export" +
                                  (options.crop.empty() ? "" : ", " + options.crop + " crop");
                auto cpu_options = options, gpu_options = options;
                gpu_options.gpu = true;
                gpu_options.quarter_turns = cpu_options.quarter_turns =
                    options.crop == "content-layer" ? 1 : 0;
                const auto cpu_files =
                    exportDocument(document, output / (folder + "-cpu.tif"), cpu_options);
                const auto gpu_files =
                    exportDocument(document, output / (folder + "-gpu.tif"), gpu_options);
                require(cpu_files.size() == gpu_files.size(), name + ": other pages exported");
                for (std::size_t i = 0; i < cpu_files.size(); ++i)
                    compare(name + (cpu_files.size() > 1 ? i ? " B" : " A" : ""),
                            tiffSamples(cpu_files[i].output), tiffSamples(gpu_files[i].output),
                            options.crop_background == "paper");
            }

            if (document.pages.front().model.diagnostics.value("mode", "") == "music") {
                auto edited = document;
                const auto &bounds = edited.pages[0].model.music_bounds;
                const double width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
                addGuide(edited, 0, {bounds[0] + .3 * width, bounds[1] + .1 * height},
                         {bounds[0] + .31 * width, bounds[1] + .9 * height}, 0);
                for (const auto &control : edited.pages[0].controls)
                    if (control.music_corner == 2) {
                        moveControlPoint(edited, 0, control.id,
                                         control.position +
                                             cv::Point2d(.01 * width, .015 * height));
                        break;
                    }
                bendMusicSide(edited, 0, 0, {bounds[0] + .5 * width, bounds[1]},
                              {bounds[0] + .5 * width, bounds[1] - .01 * height});
                comparePreviews(folder + " corrected by hand", edited, 0, {});
                comparePreviews(folder + " corrected by hand, full resolution", edited, 0, {},
                                {100000, 100000});
                comparePreviews(folder + " corrected by hand, tight crop", edited, 0,
                                crop("tight", "transparent"));
                auto keystoned = document;
                for (const int corner : {0, 1})
                    for (const auto &control : keystoned.pages[0].controls)
                        if (control.music_corner == corner) {
                            moveControlPoint(
                                keystoned, 0, control.id,
                                {corner ? bounds[2] - .12 * width : bounds[0] + .12 * width,
                                 bounds[1]});
                            break;
                        }
                const auto keystone = detail::keystoneHomography(keystoned.pages[0]);
                require(keystone.has_value(), folder + ": the corners drawn in made no keystone");
                const auto &h = *keystone;
                const double horizon = -(h(2, 0) * (bounds[0] + bounds[2]) / 2 + h(2, 2)) / h(2, 1);
                require(std::isfinite(horizon) && horizon > bounds[3],
                        folder + ": the keystone has no horizon below the page");
                setCustomCrop(
                    keystoned, 0,
                    std::array<double, 4>{bounds[0], bounds[1], bounds[2], horizon + .3 * height});
                comparePreviews(folder + " cropped past a keystone's horizon", keystoned, 0, {});
            }

            {
                const auto canvas = planCanvas(document, 0, crop("tight", "transparent"));
                const auto projection = detail::preparedProjection(document, 0);
                const auto source = sourceImage(document).bgr;
                const auto backdrop = detail::cropBackdrop(document, *projection, canvas, canvas,
                                                           crop("tight", "transparent"), 0);
                const auto &mask = backdrop ? backdrop->page : cv::Mat();
                const auto cpu = detail::warpedRows(source, *projection, document.analysis_scale,
                                                    canvas, 0, canvas.size.height, mask);
                detail::GpuRender windowed(source, *projection, document.analysis_scale, canvas,
                                           backdrop ? &*backdrop : nullptr, source.total() * 3 / 4);
                compare(folder + " in windows of the photograph's rows", cpu,
                        windowed.rows(0, canvas.size.height));
                int checks = 0;
                PipelineCallbacks cancel;
                cancel.cancelled = [&] { return ++checks >= 2; };
                bool stopped = false;
                try {
                    (void)windowed.rows(0, canvas.size.height, cancel);
                } catch (const OperationCancelled &) {
                    stopped = true;
                }
                require(stopped && checks == 2,
                        "GPU rendering did not cancel between its internal passes");
            }
        }
        std::cout << "GPU renders agree with the CPU's: of " << std::fixed << std::setprecision(0)
                  << compared << " samples, " << std::setprecision(4) << 100. * one_level / compared
                  << "% differ by one level, " << std::setprecision(0) << more_levels << " ("
                  << std::setprecision(5) << 100. * more_levels / compared
                  << "%) by more, at most by " << std::setprecision(0) << largest_difference
                  << ".\n";
#if DEWARPER_GPU
        checkFailures(work, output);
#endif
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "GPU check failed: " << error.what() << "\n";
        return 1;
    }
}
