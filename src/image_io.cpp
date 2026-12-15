#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <stdio.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syslimits.h>
#include <unistd.h>
#elif defined(__linux__)
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <linux/fs.h>
#include <fcntl.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "dewarper/image_io.hpp"
#include "dewarper/orientation.hpp"
#include "dewarper/pipeline.hpp"
#include "output_names.hpp"
#include "parallel.hpp"
#include "source_pyramid.hpp"
#include "source_stamp.hpp"
#include "tiff_work.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <oneapi/tbb/task_group.h>
#if __has_include(<MagickWand/MagickWand.h>)
#include <MagickWand/MagickWand.h>
#else
#include <wand/MagickWand.h>
#endif
#include <tiffio.h>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <locale>
#include <sstream>
#include <algorithm>
#include <memory>
#include <mutex>
#include <deque>
#include <set>
#include <vector>
#include <exception>
#include <atomic>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <chrono>

namespace dewarper {
namespace {
using Wand = std::unique_ptr<MagickWand, decltype(&DestroyMagickWand)>;
using Tiff = std::unique_ptr<TIFF, decltype(&TIFFClose)>;

constexpr int maximum_decoded_pixels = 300000000;
constexpr std::size_t maximum_side = std::numeric_limits<short>::max() - 1;

cv::Size checkedImageSize(std::size_t width, std::size_t height) {
    if (!width || !height || width > maximum_decoded_pixels / height)
        throw Error("input image is too large");
    if (std::max(width, height) > maximum_side)
        throw Error("input image is wider or taller than %zu pixels", maximum_side);
    return {static_cast<int>(width), static_cast<int>(height)};
}

#ifndef TIFFLIB_MAJOR_VERSION
std::recursive_mutex legacyCodecMutex;
#endif

#ifdef TIFFLIB_MAJOR_VERSION
using TiffOptions = std::unique_ptr<TIFFOpenOptions, decltype(&TIFFOpenOptionsFree)>;
TiffOptions quietOptions() {
    TiffOptions options(TIFFOpenOptionsAlloc(), TIFFOpenOptionsFree);
    const auto ignore_diagnostic = [](TIFF *, void *, const char *, const char *, va_list) {
        return 1;
    };
    TIFFOpenOptionsSetErrorHandlerExtR(options.get(), ignore_diagnostic, nullptr);
    TIFFOpenOptionsSetWarningHandlerExtR(options.get(), ignore_diagnostic, nullptr);
    return options;
}
#endif

TIFF *openTiff(const std::filesystem::path &path, const char *mode) {
#ifdef TIFFLIB_MAJOR_VERSION
    const auto options = quietOptions();
#ifdef _WIN32
    return TIFFOpenWExt(path.c_str(), mode, options.get());
#else
    return TIFFOpenExt(path.c_str(), mode, options.get());
#endif
#else
    TIFFSetErrorHandler(nullptr);
    TIFFSetErrorHandlerExt(nullptr);
    TIFFSetWarningHandler(nullptr);
    TIFFSetWarningHandlerExt(nullptr);
#ifdef _WIN32
    return TIFFOpenW(path.c_str(), mode);
#else
    return TIFFOpen(path.c_str(), mode);
#endif
#endif
}

void setOutputLayout(TIFF *tiff, cv::Size size, int channels) {
    TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, size.width);
    TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, size.height);
    TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, channels);
    if (channels == 4) {
        const uint16_t alpha = EXTRASAMPLE_UNASSALPHA;
        TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, 1, &alpha);
    }
    TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tiff, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tiff, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
    TIFFSetField(tiff, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
}

class StripEncoder {
  public:
    StripEncoder(cv::Size size, int channels, uint32_t rows_per_strip, const char *mode) {
#ifdef TIFFLIB_MAJOR_VERSION
        auto *handle = TIFFClientOpenExt("strips", mode, &sink_, read, write, seek, close, fileSize,
                                         map, unmap, quietOptions().get());
#else
        auto *handle =
            TIFFClientOpen("strips", mode, &sink_, read, write, seek, close, fileSize, map, unmap);
#endif
        if (!handle)
            throw Error("cannot start TIFF compression");
        tiff_.reset(handle);
        setOutputLayout(handle, size, channels);
        TIFFSetField(handle, TIFFTAG_ROWSPERSTRIP, rows_per_strip);
    }
    std::vector<unsigned char> encode(uint32_t index, const cv::Mat &rgb) {
        std::vector<unsigned char> bytes;
        sink_.capture = &bytes;
        const auto written = TIFFWriteEncodedStrip(
            tiff_.get(), index, rgb.data, static_cast<tmsize_t>(rgb.total() * rgb.elemSize()));
        sink_.capture = nullptr;
        if (written < 0)
            throw Error("failed compressing TIFF pixels");
        return bytes;
    }

  private:
    struct Sink {
        std::vector<unsigned char> *capture = nullptr;
        toff_t position = 0, size = 0;
    };
    static Sink &sinkOf(thandle_t handle) { return *static_cast<Sink *>(handle); }
    static tmsize_t read(thandle_t, void *, tmsize_t) { return 0; }
    static tmsize_t write(thandle_t handle, void *data, tmsize_t count) {
        auto &sink = sinkOf(handle);
        if (sink.capture) {
            const auto *bytes = static_cast<const unsigned char *>(data);
            sink.capture->insert(sink.capture->end(), bytes, bytes + count);
        }
        sink.position += static_cast<toff_t>(count);
        sink.size = std::max(sink.size, sink.position);
        return count;
    }
    static toff_t seek(thandle_t handle, toff_t offset, int whence) {
        auto &sink = sinkOf(handle);
        const toff_t base = whence == SEEK_CUR ? sink.position : whence == SEEK_END ? sink.size : 0;
        return sink.position = base + offset;
    }
    static int close(thandle_t) { return 0; }
    static toff_t fileSize(thandle_t handle) { return sinkOf(handle).size; }
    static int map(thandle_t, void **, toff_t *) { return 0; }
    static void unmap(thandle_t, void *, toff_t) {}

    Sink sink_;
    Tiff tiff_{nullptr, TIFFClose};
};

Tiff openInputTiff(const std::filesystem::path &path) {
    auto *handle = openTiff(path, "r");
    if (!handle)
        throw Error("cannot read TIFF input: %s", path.u8string());
    return Tiff(handle, TIFFClose);
}

bool hasTiffSignature(const unsigned char *header, std::size_t length) {
    if (length < 4)
        return false;
    return (header[0] == 'I' && header[1] == 'I' && (header[2] == 42 || header[2] == 43) &&
            header[3] == 0) ||
           (header[0] == 'M' && header[1] == 'M' && header[2] == 0 &&
            (header[3] == 42 || header[3] == 43));
}

bool isTiffFile(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw Error("cannot open input: %s", path.u8string());
    unsigned char header[4] = {};
    stream.read(reinterpret_cast<char *>(header), sizeof(header));
    if (!stream.gcount())
        throw NotAnImage(Message("empty input image"));
    return hasTiffSignature(header, static_cast<std::size_t>(stream.gcount()));
}

struct TiffFrame {
    Tiff tiff;
    cv::Size size;
};
TiffFrame openTiffFrame(const std::filesystem::path &path, std::size_t frame) {
    auto tiff = openInputTiff(path);
    if (frame > std::numeric_limits<tdir_t>::max() ||
        !TIFFSetDirectory(tiff.get(), static_cast<tdir_t>(frame)))
        throw std::out_of_range("TIFF source frame is out of range");
    uint32_t width = 0, height = 0;
    TIFFGetField(tiff.get(), TIFFTAG_IMAGEWIDTH, &width);
    TIFFGetField(tiff.get(), TIFFTAG_IMAGELENGTH, &height);
    return {std::move(tiff), checkedImageSize(width, height)};
}

SourceInfo inspectTiff(const std::filesystem::path &path) {
    auto tiff = openInputTiff(path);
    const auto directory_count = TIFFNumberOfDirectories(tiff.get());
    if (!directory_count)
        throw Error("TIFF input contains no image directories");
    return {static_cast<std::size_t>(directory_count)};
}

enum class Alpha { None, Associated, Unassociated };

Alpha directoryAlpha(TIFF *tiff) {
    uint16_t samples = 0, photometric = 0, extra = 0;
    uint16_t *extra_types = nullptr;
    TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLESPERPIXEL, &samples);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_EXTRASAMPLES, &extra, &extra_types);
    if (!TIFFGetField(tiff, TIFFTAG_PHOTOMETRIC, &photometric) || extra != 1 || !extra_types)
        return Alpha::None;
    const bool grey =
        photometric == PHOTOMETRIC_MINISBLACK || photometric == PHOTOMETRIC_MINISWHITE;
    if (samples != (grey ? 2 : photometric == PHOTOMETRIC_RGB ? 4 : 0))
        return Alpha::None;
    return extra_types[0] == EXTRASAMPLE_ASSOCALPHA   ? Alpha::Associated
           : extra_types[0] == EXTRASAMPLE_UNASSALPHA ? Alpha::Unassociated
                                                      : Alpha::None;
}

cv::Mat eightBitSamples(const cv::Mat &sixteen_bit) {
    cv::Mat eight_bit(sixteen_bit.size(), CV_MAKETYPE(CV_8U, sixteen_bit.channels()));
    const double scale = 1 / 257.;
    for (int y = 0; y < sixteen_bit.rows; ++y) {
        const auto *source = sixteen_bit.ptr<std::uint16_t>(y);
        auto *destination = eight_bit.ptr<unsigned char>(y);
        for (int x = 0; x < sixteen_bit.cols * sixteen_bit.channels(); ++x)
            destination[x] = static_cast<unsigned char>(
                std::clamp(static_cast<double>(source[x]) * scale, 0., 255.));
    }
    return eight_bit;
}

unsigned char onWhite(unsigned int value, unsigned int alpha, bool associated) {
    return static_cast<unsigned char>(associated
                                          ? std::min(255U, value + 255 - alpha)
                                          : (value * alpha + 255 * (255 - alpha) + 127) / 255);
}

cv::Mat compositedOnWhite(const cv::Mat &samples, bool associated, bool rgb) {
    const int channels = samples.channels();
    cv::Mat bgr(samples.size(), CV_8UC3);
    detail::parallelChunks(samples.rows, 64, [&](int begin, int end) {
        for (int y = begin; y < end; ++y) {
            const auto *source = samples.ptr<unsigned char>(y);
            auto *destination = bgr.ptr<cv::Vec3b>(y);
            for (int x = 0; x < samples.cols; ++x, source += channels) {
                const unsigned int alpha = source[channels - 1];
                if (channels == 2)
                    destination[x] = cv::Vec3b::all(onWhite(source[0], alpha, associated));
                else
                    destination[x] = cv::Vec3b(onWhite(source[rgb ? 2 : 0], alpha, associated),
                                               onWhite(source[1], alpha, associated),
                                               onWhite(source[rgb ? 0 : 2], alpha, associated));
            }
        }
    });
    return bgr;
}

cv::Mat decodeStripsInParallel(const std::filesystem::path &path, std::size_t frame, TIFF *tiff,
                               uint32_t width, uint32_t height, Alpha alpha, bool &damaged) {
    uint16_t samples = 0, bits = 0, planar = 0, photometric = 0, format = SAMPLEFORMAT_UINT,
             compression = COMPRESSION_NONE, extra = 0;
    uint16_t *extra_types = nullptr;
    uint32_t rows_per_strip = 0;
    TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLESPERPIXEL, &samples);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_PLANARCONFIG, &planar);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLEFORMAT, &format);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_COMPRESSION, &compression);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_EXTRASAMPLES, &extra, &extra_types);
    TIFFGetFieldDefaulted(tiff, TIFFTAG_ROWSPERSTRIP, &rows_per_strip);
    const bool photometric_known = TIFFGetField(tiff, TIFFTAG_PHOTOMETRIC, &photometric);
    const uint16_t alpha_samples = alpha == Alpha::None ? 0 : 1;
    const bool rgb = samples == 3 + alpha_samples && photometric == PHOTOMETRIC_RGB,
               grey = samples == 1 + alpha_samples && photometric == PHOTOMETRIC_MINISBLACK;
    const bool lossless = compression == COMPRESSION_NONE || compression == COMPRESSION_LZW ||
                          compression == COMPRESSION_ADOBE_DEFLATE ||
                          compression == COMPRESSION_DEFLATE || compression == COMPRESSION_PACKBITS;
    if (!photometric_known || !(rgb || grey) || TIFFIsTiled(tiff) ||
        !(bits == 8 || (bits == 16 && alpha_samples)) || planar != PLANARCONFIG_CONTIG ||
        format != SAMPLEFORMAT_UINT || extra != alpha_samples || !lossless || rows_per_strip == 0)
        return {};
    rows_per_strip = std::min(rows_per_strip, height);
    const uint32_t strips = TIFFNumberOfStrips(tiff);
    cv::Mat pixels(static_cast<int>(height), static_cast<int>(width),
                   CV_MAKETYPE(bits == 8 ? CV_8U : CV_16U, samples));
    if (strips != (height + rows_per_strip - 1) / rows_per_strip ||
        TIFFScanlineSize64(tiff) != static_cast<uint64_t>(pixels.step[0]))
        return {};
    std::atomic<uint32_t> next{0};
    std::atomic<bool> failed{false}, unreadable{false};
    const int workers =
        static_cast<int>(std::min({8u, strips, static_cast<unsigned>(detail::workerCount())}));
    detail::parallelTasks(workers, [&](int) {
        try {
            const auto own = openTiffFrame(path, frame).tiff;
            for (uint32_t strip = next++; strip < strips && !failed; strip = next++) {
                const uint32_t row = strip * rows_per_strip,
                               rows = std::min(rows_per_strip, height - row);
                const auto size =
                    static_cast<tmsize_t>(rows) * static_cast<tmsize_t>(pixels.step[0]);
                if (TIFFReadEncodedStrip(own.get(), strip, pixels.ptr(static_cast<int>(row)),
                                         size) != size)
                    unreadable = failed = true;
            }
        } catch (const std::exception &) {
            failed = true;
        }
    });
    damaged = damaged || unreadable;
    if (failed)
        return {};
    return pixels;
}

cv::Mat decodeTiffFrame(const std::filesystem::path &path, std::size_t source_frame,
                        ImageMetadata &metadata, int &orientation, bool &damaged,
                        bool exact_layout = false) {
    const auto [tiff, size] = openTiffFrame(path, source_frame);
    const auto width = static_cast<uint32_t>(size.width),
               height = static_cast<uint32_t>(size.height);
    uint16_t tiff_orientation = ORIENTATION_TOPLEFT, resolution_unit = RESUNIT_NONE;
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_ORIENTATION, &tiff_orientation);
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_RESOLUTIONUNIT, &resolution_unit);
    float x_resolution = 0, y_resolution = 0;
    const bool has_resolution = TIFFGetField(tiff.get(), TIFFTAG_XRESOLUTION, &x_resolution) &&
                                TIFFGetField(tiff.get(), TIFFTAG_YRESOLUTION, &y_resolution) &&
                                x_resolution > 0 && y_resolution > 0;
    uint16_t photometric = 0;
    uint32_t profile_size = 0;
    void *profile = nullptr;
    TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_PHOTOMETRIC, &photometric);
    const bool has_profile = photometric == PHOTOMETRIC_RGB &&
                             TIFFGetField(tiff.get(), TIFFTAG_ICCPROFILE, &profile_size, &profile);
    std::vector<unsigned char> icc;
    if (has_profile) {
        const auto *begin = static_cast<const unsigned char *>(profile);
        icc.assign(begin, begin + profile_size);
    }
    TIFFSetField(tiff.get(), TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    const auto alpha = directoryAlpha(tiff.get());
    cv::Mat bgr, samples = decodeStripsInParallel(path, source_frame, tiff.get(), width, height,
                                                  alpha, damaged);
    if (samples.depth() == CV_16U)
        samples = eightBitSamples(samples);
    if (!samples.empty()) {
        if (alpha != Alpha::None)
            bgr = compositedOnWhite(samples, alpha == Alpha::Associated, true);
        else
            cv::cvtColor(samples, bgr,
                         samples.channels() == 3 ? cv::COLOR_RGB2BGR : cv::COLOR_GRAY2BGR);
    } else {
        if (exact_layout && alpha == Alpha::None)
            return {};
        std::vector<uint32_t> raster(static_cast<std::size_t>(width) * height);
        if (!TIFFReadRGBAImageOriented(tiff.get(), width, height, raster.data(),
                                       ORIENTATION_TOPLEFT, 1))
            return {};
        bgr.create(static_cast<int>(height), static_cast<int>(width), CV_8UC3);
        const bool associated = alpha != Alpha::Unassociated || photometric == PHOTOMETRIC_RGB;
        for (uint32_t y = 0; y < height; ++y) {
            const uint32_t *source = raster.data() + static_cast<std::size_t>(y) * width;
            auto *destination = bgr.ptr<cv::Vec3b>(static_cast<int>(y));
            for (uint32_t x = 0; x < width; ++x) {
                const auto pixel = source[x];
                const unsigned int opacity = TIFFGetA(pixel);
                destination[x] = cv::Vec3b(onWhite(TIFFGetB(pixel), opacity, associated),
                                           onWhite(TIFFGetG(pixel), opacity, associated),
                                           onWhite(TIFFGetR(pixel), opacity, associated));
            }
        }
    }
    orientation = tiff_orientation;
    if (has_resolution &&
        (resolution_unit == RESUNIT_INCH || resolution_unit == RESUNIT_CENTIMETER)) {
        metadata.x_dpi = x_resolution * (resolution_unit == RESUNIT_CENTIMETER ? 2.54 : 1.);
        metadata.y_dpi = y_resolution * (resolution_unit == RESUNIT_CENTIMETER ? 2.54 : 1.);
    }
    if (has_profile)
        metadata.icc = std::move(icc);
    return bgr;
}

std::vector<unsigned char> readFileBytes(const std::filesystem::path &path,
                                         const std::function<void()> &checkpoint) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw Error("cannot open input: %s", path.u8string());
    if (checkpoint)
        checkpoint();
    std::vector<unsigned char> bytes;
    if (!stream.seekg(0, std::ios::end) || stream.tellg() < 0)
        throw Error("cannot determine input size: %s", path.u8string());
    bytes.resize(static_cast<std::size_t>(stream.tellg()));
    stream.seekg(0);
    constexpr std::size_t chunk_size = std::size_t(1) << 20;
    for (std::size_t offset = 0; offset < bytes.size();) {
        if (checkpoint)
            checkpoint();
        const auto count = std::min(chunk_size, bytes.size() - offset);
        stream.read(reinterpret_cast<char *>(bytes.data() + offset),
                    static_cast<std::streamsize>(count));
        if (stream.bad() || static_cast<std::size_t>(stream.gcount()) != count)
            throw Error("input image changed or could not be read: %s", path.u8string());
        offset += count;
    }
    if (checkpoint)
        checkpoint();
    return bytes;
}

bool pingEncodedImage(MagickWand *wand, const std::vector<unsigned char> &bytes,
                      const std::function<void()> &checkpoint) {
    if (MagickPingImageBlob(wand, bytes.data(), bytes.size()) != MagickFalse)
        return true;

    if (checkpoint)
        checkpoint();
    ClearMagickWand(wand);
    const std::unique_ptr<FILE, decltype(&std::fclose)> stream(std::tmpfile(), std::fclose);
    if (!stream)
        throw Error("cannot create input image metadata stream");
    constexpr std::size_t chunk_size = std::size_t(1) << 20;
    for (std::size_t offset = 0; offset < bytes.size();) {
        if (checkpoint)
            checkpoint();
        const auto count = std::min(chunk_size, bytes.size() - offset);
        if (std::fwrite(bytes.data() + offset, 1, count, stream.get()) != count)
            throw Error("cannot write input image metadata stream");
        offset += count;
    }
    if (std::fflush(stream.get()) != 0 || std::fseek(stream.get(), 0, SEEK_SET) != 0)
        throw Error("cannot rewind input image metadata stream");
    if (checkpoint)
        checkpoint();
    const bool readable = MagickPingImageFile(wand, stream.get()) != MagickFalse;
    if (checkpoint)
        checkpoint();
    return readable;
}

bool magickFoundDamage(MagickWand *wand) {
    const auto damage = [](ExceptionType severity) {
        return severity >= ErrorException || severity == CorruptImageWarning;
    };
    if (damage(MagickGetExceptionType(wand)))
        return true;
#if MagickLibVersion < 0x700
    if (MagickGetNumberImages(wand) > 0)
        for (const Image *image = GetFirstImageInList(GetImageFromMagickWand(wand)); image;
             image = GetNextImageInList(image))
            if (damage(image->exception.severity))
                return true;
#endif
    return false;
}
std::optional<double> exifNumber(MagickWand *wand, const char *name) {
    const std::unique_ptr<char, decltype(&MagickRelinquishMemory)> text(
        MagickGetImageProperty(wand, name), MagickRelinquishMemory);
    if (!text)
        return std::nullopt;
    std::istringstream input(text.get());
    input.imbue(std::locale::classic());
    double numerator = 0, denominator = 1;
    char slash = 0;
    if (!(input >> numerator) || (input >> slash && (slash != '/' || !(input >> denominator))))
        return std::nullopt;
    const double value = numerator / denominator;
    return std::isfinite(value) && value > 0 ? std::optional(value) : std::nullopt;
}
std::optional<double> exifFocalLength(MagickWand *wand) {
    const double width = MagickGetImageWidth(wand), height = MagickGetImageHeight(wand),
                 diagonal = std::sqrt(width * width + height * height);
    double scale = 1;
    if (const auto recorded_width = exifNumber(wand, "exif:PixelXDimension"),
        recorded_height = exifNumber(wand, "exif:PixelYDimension");
        recorded_width && recorded_height) {
        const bool turned = (width > height) != (*recorded_width > *recorded_height);
        scale = width / (turned ? *recorded_height : *recorded_width);
        if (std::abs(height / (turned ? *recorded_width : *recorded_height) / scale - 1) > .01)
            return std::nullopt;
    }
    std::optional<double> focal;
    const auto millimetres = exifNumber(wand, "exif:FocalLength"),
               resolution = exifNumber(wand, "exif:FocalPlaneXResolution");
    const auto unit = exifNumber(wand, "exif:FocalPlaneResolutionUnit").value_or(2);
    if (millimetres && resolution && (unit == 2 || unit == 3 || unit == 4))
        focal = *millimetres * *resolution / (unit == 2 ? 25.4 : unit == 3 ? 10. : 1.) * scale;
    else if (const auto equivalent = exifNumber(wand, "exif:FocalLengthIn35mmFilm"))
        focal = *equivalent * diagonal / std::sqrt(36. * 36. + 24. * 24.);
    if (focal && *focal > .3 * diagonal && *focal < 6 * diagonal)
        return focal;
    return std::nullopt;
}
bool jpegWithoutEnd(const std::vector<unsigned char> &bytes) {
    return bytes.size() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 &&
           !(bytes[bytes.size() - 2] == 0xFF && bytes.back() == 0xD9);
}

std::filesystem::path executablePath() {
    std::filesystem::path executable;
#ifdef _WIN32
    std::vector<wchar_t> buffer(1024);
    for (;;) {
        DWORD length =
            GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (!length)
            return {};
        if (length < buffer.size()) {
            executable = std::wstring(buffer.data(), length);
            break;
        }
        if (buffer.size() >= 32768)
            return {};
        buffer.resize(buffer.size() * 2);
    }
#elif defined(__APPLE__)
    uint32_t length = 0;
    _NSGetExecutablePath(nullptr, &length);
    if (!length)
        return {};
    std::vector<char> buffer(length);
    if (_NSGetExecutablePath(buffer.data(), &length) != 0)
        return {};
    executable = buffer.data();
#elif defined(__linux__)
    std::vector<char> buffer(1024);
    for (;;) {
        const auto length = readlink("/proc/self/exe", buffer.data(), buffer.size());
        if (length < 0)
            return {};
        if (static_cast<size_t>(length) < buffer.size()) {
            executable = std::string(buffer.data(), static_cast<size_t>(length));
            break;
        }
        if (buffer.size() >= 1024 * 1024)
            return {};
        buffer.resize(buffer.size() * 2);
    }
#else
    return {};
#endif
    std::error_code error;
    auto resolved = std::filesystem::canonical(executable, error);
    return error ? executable : resolved;
}

std::filesystem::path executableDirectory() { return executablePath().parent_path(); }

void setResourcePathIfMissing(const char *name, const std::filesystem::path &directory) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error))
        return;
#ifdef _WIN32
    const std::wstring wide_name(name, name + std::strlen(name));
    SetLastError(ERROR_SUCCESS);
    const DWORD length = GetEnvironmentVariableW(wide_name.c_str(), nullptr, 0);
    if (length || GetLastError() != ERROR_ENVVAR_NOT_FOUND)
        return;
    if (!SetEnvironmentVariableW(wide_name.c_str(), directory.c_str()))
        throw Error("cannot configure bundled ImageMagick resource path");
#else
    if (std::getenv(name) != nullptr)
        return;
    if (setenv(name, directory.c_str(), 0) != 0)
        throw Error("cannot configure bundled ImageMagick resource path");
#endif
}

#ifdef __linux__
void leadMagickConfiguration(const std::filesystem::path &directory) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error))
        return;
    auto folders = directory.string();
    if (const char *configured = std::getenv("MAGICK_CONFIGURE_PATH"))
        folders += std::string(":") + configured;
    if (setenv("MAGICK_CONFIGURE_PATH", folders.c_str(), 1) != 0)
        throw Error("cannot configure bundled ImageMagick resource path");
}
#endif

void configureBundledMagickResources() {
    const auto executable_directory = executableDirectory();
    if (executable_directory.empty())
        return;
    std::vector<std::filesystem::path> candidates;
#ifdef __APPLE__
    candidates.push_back(executable_directory.parent_path() / "Resources" / "ImageMagick");
#endif
    candidates.push_back(executable_directory / "resources" / "ImageMagick");
#ifdef __APPLE__
    candidates.push_back(executable_directory / "Dewarper.app" / "Contents" / "Resources" /
                         "ImageMagick");
#elif defined(__linux__)
    candidates.push_back(executable_directory / DEWARPER_DATA_FROM_PROGRAMS / "ImageMagick");
#endif
    for (const auto &root : candidates) {
#ifdef __linux__
        leadMagickConfiguration(root / "config");
#else
        setResourcePathIfMissing("MAGICK_CONFIGURE_PATH", root / "config");
#endif
        setResourcePathIfMissing("MAGICK_CODER_MODULE_PATH", root / "coders");
        setResourcePathIfMissing("MAGICK_CODER_FILTER_PATH", root / "filters");
    }
}

constexpr const char *magick_policy = R"(<policymap>
  <policy domain="delegate" rights="none" pattern="*"/>
  <policy domain="path" rights="none" pattern="@*"/>
  <policy domain="coder" rights="none" pattern="*"/>
  <policy domain="coder" rights="read"
    pattern="{AVIF,BMP,EXR,GIF,HEIC,J2K,JP2,JPC,JPEG,MIFF,PNG,TIFF,TIFF64,WEBP}"/>
</policymap>)";

void initializeMagick() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        configureBundledMagickResources();
        const auto executable = executablePath();
        std::error_code error;
        if (!executable.is_absolute() || !std::filesystem::is_regular_file(executable, error))
            throw Error(
                "cannot determine the application executable for image-library initialization");
        const auto client_path = executable.u8string();
        MagickCoreGenesis(client_path.c_str(), MagickFalse);
        MagickWandGenesis();
        const std::unique_ptr<ExceptionInfo, decltype(&DestroyExceptionInfo)> exception(
            AcquireExceptionInfo(), DestroyExceptionInfo);
#if MagickLibVersion < 0x700
        PolicyComponentTerminus();
#endif
        if (!SetMagickSecurityPolicy(magick_policy, exception.get()))
            throw Error("cannot set ImageMagick's security policy");
    });
}

[[noreturn]] void throwUnreadable(MagickWand *wand, const std::filesystem::path &path) {
    if (MagickGetExceptionType(wand) == PolicyError)
        throw NotAnImage(Message("not an image format Dewarper reads: %s", path.u8string()));
    throw NotAnImage(
        Message("cannot determine input image dimensions safely: %s", path.u8string()));
}

void applyExifOrientation(cv::Mat &image, int orientation) {
    switch (orientation) {
    case 2:
        cv::flip(image, image, 1);
        break;
    case 3:
        cv::rotate(image, image, cv::ROTATE_180);
        break;
    case 4:
        cv::flip(image, image, 0);
        break;
    case 5:
        cv::transpose(image, image);
        break;
    case 6:
        cv::rotate(image, image, cv::ROTATE_90_CLOCKWISE);
        break;
    case 7:
        cv::transpose(image, image);
        cv::flip(image, image, -1);
        break;
    case 8:
        cv::rotate(image, image, cv::ROTATE_90_COUNTERCLOCKWISE);
        break;
    default:
        break;
    }
}

cv::Mat normalizeToEightBitBgr(const cv::Mat &input) {
    cv::Mat eight_bit;
    if (input.depth() == CV_8U)
        eight_bit = input;
    else if (input.depth() == CV_16U)
        eight_bit = eightBitSamples(input);
    else {
        cv::Mat values;
        input.convertTo(values, CV_64F);
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (int y = 0; y < values.rows; ++y)
            for (int x = 0; x < values.cols * values.channels(); ++x) {
                const double pixel = values.ptr<double>(y)[x];
                if (std::isfinite(pixel)) {
                    low = std::min(low, pixel);
                    high = std::max(high, pixel);
                }
            }
        if (!std::isfinite(low))
            throw Error("image contains no finite pixel values");
        double scale = 1, offset = 0;
        if (input.depth() == CV_32S && high > 255 && high <= 65535 && low >= 0)
            scale = 1 / 257.;
        else if ((input.depth() == CV_32F || input.depth() == CV_64F) && low >= 0 && high <= 1)
            scale = 255;
        else if (low < 0 || high > 255) {
            scale = 255 / std::max(high - low, 1e-12);
            offset = -low * scale;
        }
        eight_bit.create(input.size(), CV_MAKETYPE(CV_8U, input.channels()));
        for (int y = 0; y < values.rows; ++y)
            for (int x = 0; x < values.cols * values.channels(); ++x) {
                double pixel = values.ptr<double>(y)[x] * scale + offset;
                if (std::isnan(pixel))
                    pixel = 0;
                eight_bit.ptr<unsigned char>(y)[x] =
                    static_cast<unsigned char>(std::clamp(pixel, 0., 255.));
            }
    }
    cv::Mat bgr;
    if (eight_bit.channels() == 1)
        cv::cvtColor(eight_bit, bgr, cv::COLOR_GRAY2BGR);
    else if (eight_bit.channels() == 3)
        bgr = eight_bit;
    else if (eight_bit.channels() == 4)
        bgr = compositedOnWhite(eight_bit, false, false);
    else
        throw Error("unsupported number of decoded image channels");
    return bgr;
}
} // namespace

SourceInfo inspectSource(const std::filesystem::path &path) {
#ifndef TIFFLIB_MAJOR_VERSION
    std::lock_guard<std::recursive_mutex> codec_lock(legacyCodecMutex);
#endif
    return isTiffFile(path) ? inspectTiff(path) : SourceInfo{};
}

cv::Size inspectImageSize(const std::filesystem::path &path, std::size_t source_frame) {
#ifndef TIFFLIB_MAJOR_VERSION
    std::lock_guard<std::recursive_mutex> codec_lock(legacyCodecMutex);
#endif
    if (isTiffFile(path))
        return openTiffFrame(path, source_frame).size;
    if (source_frame != 0)
        throw std::out_of_range("input source frame is out of range");
    initializeMagick();
#ifdef _WIN32
    auto *file = _wfopen(path.c_str(), L"rb");
#else
    auto *file = std::fopen(path.c_str(), "rb");
#endif
    const std::unique_ptr<FILE, decltype(&std::fclose)> input(file, std::fclose);
    if (!input)
        throw Error("cannot open input: %s", path.u8string());
    Wand wand(NewMagickWand(), DestroyMagickWand);
    if (MagickPingImageFile(wand.get(), input.get()) == MagickFalse ||
        MagickSetIteratorIndex(wand.get(), 0) == MagickFalse)
        throwUnreadable(wand.get(), path);
    return checkedImageSize(MagickGetImageWidth(wand.get()), MagickGetImageHeight(wand.get()));
}

namespace {
bool showsFirstPageReduced(const std::filesystem::path &path, uint32_t width, uint32_t height,
                           uint32_t first_width, uint32_t first_height) {
    if (!width || !height || 2 * width > first_width || 2 * height > first_height)
        return false;
    const double shape = double(width) / height, first_shape = double(first_width) / first_height;
    const bool upright = std::abs(shape / first_shape - 1.) <= .03;
    const bool turned = std::abs(shape * first_shape - 1.) <= .03;
    if (!upright && !turned)
        return false;
    ImageMetadata metadata;
    int orientation = 1;
    bool damaged = false;
    const cv::Mat first = decodeTiffFrame(path, 0, metadata, orientation, damaged),
                  second = decodeTiffFrame(path, 1, metadata, orientation, damaged);
    if (first.empty() || second.empty())
        return false;
    const cv::Size compared(std::max(1, second.cols / 2), std::max(1, second.rows / 2));
    cv::Mat small, gray;
    cv::cvtColor(second, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    cv::resize(gray, gray, compared, 0, 0, cv::INTER_AREA);
    const auto alike = [&](const cv::Mat &reduced) {
        cv::Mat a;
        cv::cvtColor(reduced, a, cv::COLOR_BGR2GRAY);
        a.convertTo(a, CV_32F);
        cv::resize(a, a, compared, 0, 0, cv::INTER_AREA);
        cv::Scalar mean_a, deviation_a, mean_b, deviation_b;
        cv::meanStdDev(a, mean_a, deviation_a);
        cv::meanStdDev(gray, mean_b, deviation_b);
        if (deviation_a[0] < 1. || deviation_b[0] < 1.)
            return std::abs(mean_a[0] - mean_b[0]) < 8.;
        const double correlation =
            cv::mean((a - mean_a[0]).mul(gray - mean_b[0]))[0] / (deviation_a[0] * deviation_b[0]);
        return correlation >= .85;
    };
    for (const int turns : upright ? std::vector<int>{0, 2} : std::vector<int>{1, 3}) {
        cv::Mat turned_first = first;
        if (turns)
            cv::rotate(first, turned_first,
                       turns == 1   ? cv::ROTATE_90_COUNTERCLOCKWISE
                       : turns == 2 ? cv::ROTATE_180
                                    : cv::ROTATE_90_CLOCKWISE);
        cv::resize(turned_first, small, second.size(), 0, 0, cv::INTER_AREA);
        if (alike(small))
            return true;
    }
    return false;
}
} // namespace

std::vector<std::size_t> tiffThumbnails(const std::filesystem::path &path) {
#ifndef TIFFLIB_MAJOR_VERSION
    std::lock_guard<std::recursive_mutex> codec_lock(legacyCodecMutex);
#endif
    try {
        if (!isTiffFile(path))
            return {};
    } catch (const Error &) {
        return {};
    }
    auto tiff = openInputTiff(path);
    const auto count = TIFFNumberOfDirectories(tiff.get());
    std::vector<std::size_t> thumbnails;
    uint32_t first_width = 0, first_height = 0;
    for (tdir_t directory = 0; directory < count; ++directory) {
        if (!TIFFSetDirectory(tiff.get(), directory))
            break;
        uint32_t width = 0, height = 0, subfile = 0;
        TIFFGetField(tiff.get(), TIFFTAG_IMAGEWIDTH, &width);
        TIFFGetField(tiff.get(), TIFFTAG_IMAGELENGTH, &height);
        TIFFGetFieldDefaulted(tiff.get(), TIFFTAG_SUBFILETYPE, &subfile);
        if (!directory) {
            first_width = width;
            first_height = height;
        } else if ((subfile & FILETYPE_REDUCEDIMAGE) ||
                   (directory == 1 &&
                    showsFirstPageReduced(path, width, height, first_width, first_height)))
            thumbnails.push_back(directory);
    }
    return thumbnails;
}

bool SourceInspection::matches(const std::filesystem::path &path) const {
    std::error_code error;
    if (std::filesystem::file_size(path, error) != bytes_ || error)
        return false;
    if (std::filesystem::last_write_time(path, error) != modified_ || error)
        return false;
    try {
        return detail::sourceChangeStamp(path) == changed_ && sameFile(path, source_);
    } catch (const std::filesystem::filesystem_error &) {
        return false;
    }
}

std::shared_ptr<const SourceInspection> inspectImageSource(const std::filesystem::path &path,
                                                           bool ignore_thumbnails) {
    constexpr int attempts = 3;
    for (int attempt = 1;; ++attempt) {
        auto result = std::make_shared<SourceInspection>();
        result->source_ = std::filesystem::weakly_canonical(path);
        result->bytes_ = std::filesystem::file_size(path);
        result->modified_ = std::filesystem::last_write_time(path);
        result->changed_ = detail::sourceChangeStamp(path);
        result->info_ = inspectSource(path);
        const auto thumbnails =
            ignore_thumbnails ? tiffThumbnails(path) : std::vector<std::size_t>{};
        for (std::size_t frame = 0; frame < result->info_.frame_count; ++frame)
            if (std::find(thumbnails.begin(), thumbnails.end(), frame) == thumbnails.end())
                result->frames_.push_back(frame);
        if (result->matches(path))
            return result;
        if (attempt == attempts)
            throw SourceChanged(Message("source image changed while its frames were inspected"));
        std::this_thread::sleep_for(std::chrono::milliseconds(250 * attempt));
    }
}

void raiseOpenFileLimit() {
#ifdef _WIN32
    if (_getmaxstdio() < 8192)
        _setmaxstdio(8192);
#else
    rlimit limit{};
    if (getrlimit(RLIMIT_NOFILE, &limit) != 0)
        return;
    const rlim_t wanted = std::min<rlim_t>(limit.rlim_max, 10240);
    if (limit.rlim_cur >= wanted)
        return;
    limit.rlim_cur = wanted;
    setrlimit(RLIMIT_NOFILE, &limit);
#endif
}

void keepLargeBlocksMapped() {
#if defined(__GLIBC__)
    mallopt(M_MMAP_THRESHOLD, 128 * 1024);
#endif
}

InputImage readImage(const std::filesystem::path &path, std::size_t source_frame,
                     std::optional<int> quarter_turns, const SourceInspection *inspection,
                     const std::function<void()> &checkpoint) {
    const auto check = [&] {
        if (checkpoint)
            checkpoint();
    };
    check();
#ifndef TIFFLIB_MAJOR_VERSION
    std::lock_guard<std::recursive_mutex> codec_lock(legacyCodecMutex);
#endif
    const auto decoded_stamp = detail::sourceStamp(path);
    const bool reuse_inspection = inspection && inspection->matches(path);
    const bool tiff = isTiffFile(path);
    const auto source_info = reuse_inspection ? inspection->info()
                             : tiff           ? inspectTiff(path)
                                              : SourceInfo{};
    if (source_frame >= source_info.frame_count)
        throw std::out_of_range("input source frame is out of range");
    InputImage result;
    result.source_frame_count = source_info.frame_count;
    int orientation = 1;
    const auto normalizeOrientation = [&]() {
        check();
        applyExifOrientation(result.bgr, orientation);
        if (orientation >= 5 && orientation <= 8)
            std::swap(result.metadata.x_dpi, result.metadata.y_dpi);
        check();
        if (quarter_turns) {
            result.automatic_quarter_turns = *quarter_turns;
        } else {
            const auto found = detectOrientation(result.bgr);
            result.automatic_quarter_turns = found.quarter_turns;
            result.script = found.script;
        }
        applyQuarterTurn(result.bgr, result.automatic_quarter_turns);
        if (result.automatic_quarter_turns % 2 != 0)
            std::swap(result.metadata.x_dpi, result.metadata.y_dpi);
        check();
        if (detail::sourceStamp(path) != decoded_stamp)
            throw SourceChanged(Message("source image changed while it was decoded"));
        auto identity = std::make_shared<detail::SourceIdentity>();
        identity->path = std::filesystem::weakly_canonical(path);
        identity->stamp = decoded_stamp;
        identity->frame = source_frame;
        result.source_identity = std::move(identity);
        result.pyramid = detail::SourcePyramid::make();
    };
    if (tiff) {
        result.bgr = decodeTiffFrame(path, source_frame, result.metadata, orientation,
                                     result.damaged, source_frame == 0);
        if (!result.bgr.empty()) {
            normalizeOrientation();
            return result;
        }
    }
    const auto bytes = readFileBytes(path, checkpoint);
    if (bytes.empty())
        throw NotAnImage(Message("empty input image"));
    initializeMagick();
    Wand wand(NewMagickWand(), DestroyMagickWand);
    const bool metadata_read =
        pingEncodedImage(wand.get(), bytes, checkpoint) &&
        MagickSetIteratorIndex(wand.get(), static_cast<ssize_t>(source_frame)) != MagickFalse;
    if (!metadata_read)
        throwUnreadable(wand.get(), path);
    check();
    checkedImageSize(MagickGetImageWidth(wand.get()), MagickGetImageHeight(wand.get()));
    orientation = static_cast<int>(MagickGetImageOrientation(wand.get()));
    result.metadata.focal_length = exifFocalLength(wand.get());
    double x_resolution = 0, y_resolution = 0;
    MagickGetImageResolution(wand.get(), &x_resolution, &y_resolution);
    const auto units = MagickGetImageUnits(wand.get());
    if (units == PixelsPerCentimeterResolution) {
        x_resolution *= 2.54;
        y_resolution *= 2.54;
    }
    if ((units == PixelsPerInchResolution || units == PixelsPerCentimeterResolution) &&
        x_resolution > 0 && y_resolution > 0) {
        result.metadata.x_dpi = x_resolution;
        result.metadata.y_dpi = y_resolution;
    }
    size_t profile_length = 0;
    auto *profile = MagickGetImageProfile(wand.get(), "icc", &profile_length);
    if (profile) {
        const auto colorspace = MagickGetImageColorspace(wand.get());
        if (colorspace == RGBColorspace || colorspace == sRGBColorspace)
            result.metadata.icc.assign(profile, profile + profile_length);
        MagickRelinquishMemory(profile);
    }
    const bool rotated_tiff = orientation != 1 && tiff;
    if (rotated_tiff) {
        result.bgr =
            decodeTiffFrame(path, source_frame, result.metadata, orientation, result.damaged);
        if (!result.bgr.empty()) {
            normalizeOrientation();
            return result;
        }
    }
    cv::Mat decoded;
    if (source_frame == 0 && !rotated_tiff && bytes.size() <= INT_MAX) {
        try {
            decoded = cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
        } catch (const cv::Exception &) {
        }
    }
    if (!decoded.empty() && jpegWithoutEnd(bytes)) {
        check();
        ClearMagickWand(wand.get());
        MagickClearException(wand.get());
        MagickSetOption(wand.get(), "jpeg:size", "1x1");
        if (MagickReadImageBlob(wand.get(), bytes.data(), bytes.size()) != MagickFalse &&
            magickFoundDamage(wand.get()))
            result.damaged = true;
        ClearMagickWand(wand.get());
    }
    if (decoded.empty()) {
        std::size_t total_pixels = 0;
        MagickResetIterator(wand.get());
        while (MagickNextImage(wand.get()) != MagickFalse) {
            const auto width = MagickGetImageWidth(wand.get());
            const auto height = MagickGetImageHeight(wand.get());
            checkedImageSize(width, height);
            const auto pixels = width * height;
            if (pixels > static_cast<std::size_t>(maximum_decoded_pixels) - total_pixels)
                throw Error("input image container is too large");
            total_pixels += pixels;
        }
        check();
        ClearMagickWand(wand.get());
        MagickClearException(wand.get());
        if (MagickReadImageBlob(wand.get(), bytes.data(), bytes.size()) == MagickFalse)
            throw NotAnImage(Message("cannot decode input image: %s", path.u8string()));
        result.damaged = result.damaged || magickFoundDamage(wand.get());
        if (MagickSetIteratorIndex(wand.get(), static_cast<ssize_t>(source_frame)) == MagickFalse)
            throw std::out_of_range("input source frame is out of range");
        size_t width = MagickGetImageWidth(wand.get()), height = MagickGetImageHeight(wand.get());
        checkedImageSize(width, height);
        const auto colorspace = MagickGetImageColorspace(wand.get());
        if (colorspace != UndefinedColorspace && colorspace != RGBColorspace &&
            colorspace != sRGBColorspace && colorspace != scRGBColorspace &&
            colorspace != GRAYColorspace && colorspace != LinearGRAYColorspace) {
            check();
            if (MagickTransformImageColorspace(wand.get(), sRGBColorspace) == MagickFalse)
                throw Error("cannot convert decoded image colors to RGB");
            result.metadata.icc.clear();
            check();
        }
        decoded.create(static_cast<int>(height), static_cast<int>(width), CV_8UC4);
        if (MagickExportImagePixels(wand.get(), 0, 0, width, height, "BGRA", CharPixel,
                                    decoded.data) == MagickFalse)
            throw Error("cannot export decoded image pixels");
    }
    check();
    checkedImageSize(static_cast<std::size_t>(decoded.cols),
                     static_cast<std::size_t>(decoded.rows));
    result.bgr = normalizeToEightBitBgr(decoded);
    normalizeOrientation();
    return result;
}

WriteError::Reason writeFailureReason(std::error_code error, const std::filesystem::path &folder) {
    using Reason = WriteError::Reason;
    const auto condition = error.default_error_condition();
    if (condition == std::errc::no_space_on_device || condition == std::errc::file_too_large)
        return Reason::DiskFull;
#ifdef EDQUOT
    if (condition.category() == std::generic_category() && condition.value() == EDQUOT)
        return Reason::DiskFull;
#endif
    if (condition == std::errc::permission_denied ||
        condition == std::errc::operation_not_permitted ||
        condition == std::errc::read_only_file_system)
        return Reason::NoPermission;
#ifdef _WIN32
    if (error.category() == std::system_category()) {
        if (error.value() == ERROR_DISK_FULL || error.value() == ERROR_HANDLE_DISK_FULL)
            return Reason::DiskFull;
        if (error.value() == ERROR_ACCESS_DENIED || error.value() == ERROR_WRITE_PROTECT)
            return Reason::NoPermission;
    }
#endif
    std::error_code ignored;
    const auto space = std::filesystem::space(folder, ignored);
    if (!ignored && space.available < 1024 * 1024)
        return Reason::DiskFull;
    return Reason::Other;
}

void throwWriteError(const std::filesystem::filesystem_error &error,
                     const std::filesystem::path &folder) {
    throw WriteError(writeFailureReason(error.code(), folder), Message::verbatim(error.what()));
}

namespace {
[[noreturn]] void throwFileWriteError(int error_number, const std::filesystem::path &path,
                                      const Message &what) {
    const std::error_code code(error_number, std::generic_category());
    throw WriteError(writeFailureReason(code, path.parent_path()),
                     error_number ? contextMessage("system reason", "%s: %s", what, code.message())
                                  : what);
}
template <typename... Paths>
[[noreturn]] void throwOperationError(const Message &operation, const std::filesystem::path &folder,
                                      std::error_code error, const Paths &...paths) {
    const std::filesystem::filesystem_error failure(operation.english(), paths..., error);
    const std::string described = failure.what();
    const auto at = described.find(operation.english());
    if (at == std::string::npos)
        throwWriteError(failure, folder);
    throw WriteError(writeFailureReason(error, folder),
                     contextMessage("system description", "%s%s%s", described.substr(0, at),
                                    operation, described.substr(at + operation.english().size())));
}

namespace fs = std::filesystem;
#ifdef _WIN32
std::recursive_mutex &publicationMutex() {
    static std::recursive_mutex mutex;
    return mutex;
}

#endif
struct ExportStages {
    std::mutex mutex;
    std::set<fs::path> live;
    bool closed = false;
};
ExportStages &exportStages() {
    static ExportStages stages;
    return stages;
}
void removeAbandonedStages(const fs::path &folder) {
    static std::mutex mutex;
    static std::set<fs::path> swept;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!swept.insert(folder).second)
            return;
    }
    const auto day_ago = fs::file_time_type::clock::now() - std::chrono::hours(24);
    std::error_code error;
    for (fs::directory_iterator entry(folder, error), end; !error && entry != end;
         entry.increment(error)) {
        const auto name = entry->path().filename().u8string();
        std::error_code unreadable;
        if ((name.rfind(".dewarper-export-", 0) == 0 || name.rfind(".dewarper-write-", 0) == 0) &&
            entry->is_directory(unreadable) && entry->last_write_time(unreadable) < day_ago &&
            !unreadable)
            fs::remove_all(entry->path(), unreadable);
    }
}
void writeBytesFile(const fs::path &path, const char *bytes, std::size_t size) {
    errno = 0;
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream)
        throwFileWriteError(errno, path, Message("cannot write %s", path.u8string()));
    stream.write(bytes, static_cast<std::streamsize>(size));
    stream.close();
    if (!stream)
        throwFileWriteError(errno, path, Message("cannot write %s", path.u8string()));
}
void writeTextFile(const fs::path &path, const std::string &text) {
    writeBytesFile(path, text.data(), text.size());
}
fs::path writeDiagnostic(const fs::path &folder, const fs::path &source,
                         const std::string &artifact_name,
                         const std::function<void(const fs::path &)> &writer) {
    if (fs::u8path(artifact_name).filename() != fs::u8path(artifact_name))
        throw std::invalid_argument("diagnostic artifact must be a filename");
    try {
        fs::create_directories(folder);
        const auto wanted = folder / fs::u8path(source.filename().u8string() + "." + artifact_name);
        const OutputStage stage(wanted.parent_path());
        const auto staged = stage.path() / wanted.filename();
        writer(staged);
        for (std::size_t attempt = 0;; ++attempt) {
            const auto destination = detail::numberedPath(wanted, attempt);
            if (publishOutputFile(staged, destination, false))
                return destination;
        }
    } catch (const fs::filesystem_error &error) {
        throwWriteError(error, folder);
    }
}
} // namespace

OutputStage::OutputStage(const std::filesystem::path &folder, Kind kind) : kind_(kind) {
    static std::atomic<unsigned long long> sequence{0};
    const auto parent = folder.empty() ? fs::path(".") : folder;
    removeAbandonedStages(parent);
    const char *prefix = kind == Export ? ".dewarper-export-" : ".dewarper-write-";
    for (;;) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = parent / fs::u8path(prefix + std::to_string(stamp) + "-" +
                                    std::to_string(sequence.fetch_add(1)));
        std::error_code error;
        if (fs::create_directory(path_, error))
            break;
        if (error && error != std::errc::file_exists)
            throwOperationError(Message("cannot create output staging"), parent, error, path_);
    }
    if (kind == Write)
        return;
    auto &stages = exportStages();
    std::lock_guard<std::mutex> lock(stages.mutex);
    if (stages.closed) {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
        throw OperationCancelled();
    }
    stages.live.insert(path_);
}

OutputStage::~OutputStage() {
    if (kind_ == Export) {
        auto &stages = exportStages();
        std::lock_guard<std::mutex> lock(stages.mutex);
        if (!stages.live.erase(path_))
            return;
    }
    std::error_code ignored;
    fs::remove_all(path_, ignored);
}

void removeExportStages() {
    auto &stages = exportStages();
    std::lock_guard<std::mutex> lock(stages.mutex);
    stages.closed = true;
    for (const auto &path : stages.live) {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    stages.live.clear();
}

bool sameFile(const std::filesystem::path &first, const std::filesystem::path &second) {
    if (first.empty() || second.empty())
        return false;
#ifdef _WIN32
    const std::lock_guard<std::recursive_mutex> lock(publicationMutex());

#endif
    std::error_code error;
    if (std::filesystem::equivalent(first, second, error) && !error)
        return true;
    const auto a = std::filesystem::weakly_canonical(first, error);
    if (error)
        return false;
    const auto b = std::filesystem::weakly_canonical(second, error);
    return !error && a == b;
}

#ifndef _WIN32
namespace {
[[maybe_unused]] bool noReplaceRenameMissing(const std::error_code &error) {
    return error == std::errc::not_supported || error == std::errc::operation_not_supported ||
           error == std::errc::invalid_argument || error == std::errc::function_not_supported;
}
std::error_code publishWithoutNoReplaceRename(const fs::path &temporary,
                                              const fs::path &destination) {
    std::error_code error;
    fs::create_hard_link(temporary, destination, error);
    if (!error) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        return {};
    }
    if (error != std::errc::not_supported && error != std::errc::operation_not_supported &&
        error != std::errc::operation_not_permitted && error != std::errc::function_not_supported)
        return error;
    const int claim = open(destination.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0666);
    if (claim < 0)
        return {errno, std::generic_category()};
    struct stat claimed{};
    const bool identified = fstat(claim, &claimed) == 0;
    close(claim);
    fs::rename(temporary, destination, error);
    struct stat found{};
    if (error && identified && lstat(destination.c_str(), &found) == 0 &&
        found.st_dev == claimed.st_dev && found.st_ino == claimed.st_ino && found.st_size == 0)
        unlink(destination.c_str());
    return error;
}
} // namespace
#endif

bool publishOutputFile(const std::filesystem::path &temporary,
                       const std::filesystem::path &destination, bool overwrite,
                       const std::vector<std::filesystem::path> &protected_sources) {
#ifdef _WIN32
    const std::lock_guard<std::recursive_mutex> publication_lock(publicationMutex());
#endif
    std::error_code status_error;
    if (overwrite && std::filesystem::exists(destination, status_error))
        for (const auto &source : protected_sources)
            if (sameFile(destination, source))
                throw Error("Input and output must be different files");
    std::error_code error;
#ifdef _WIN32
    const DWORD flags = MOVEFILE_WRITE_THROUGH | (overwrite ? MOVEFILE_REPLACE_EXISTING : 0);
    if (MoveFileExW(temporary.c_str(), destination.c_str(), flags))
        return true;
    const auto failure = GetLastError();
    if (!overwrite && (failure == ERROR_FILE_EXISTS || failure == ERROR_ALREADY_EXISTS))
        return false;
    error = std::error_code(failure, std::system_category());
#else
    if (overwrite) {
        std::filesystem::rename(temporary, destination, error);
    } else {
#if defined(__APPLE__)
        if (renamex_np(temporary.c_str(), destination.c_str(), RENAME_EXCL) != 0)
            error = std::error_code(errno, std::generic_category());
        if (noReplaceRenameMissing(error))
            error = publishWithoutNoReplaceRename(temporary, destination);
#elif defined(__linux__) && defined(SYS_renameat2)
        if (syscall(SYS_renameat2, AT_FDCWD, temporary.c_str(), AT_FDCWD, destination.c_str(),
                    RENAME_NOREPLACE) != 0)
            error = std::error_code(errno, std::generic_category());
        if (noReplaceRenameMissing(error))
            error = publishWithoutNoReplaceRename(temporary, destination);
#else
        error = publishWithoutNoReplaceRename(temporary, destination);
#endif
    }
    if (!error)
        return true;
    if (!overwrite && error == std::errc::file_exists)
        return false;
#endif
    throwOperationError(Message("cannot publish output"), destination.parent_path(), error,
                        temporary, destination);
}

void writeOutputFile(const std::filesystem::path &path,
                     const std::function<void(const std::filesystem::path &)> &writer,
                     bool overwrite, const std::vector<std::filesystem::path> &protected_sources) {
    const OutputStage stage(path.parent_path());
    const auto staged = stage.path() / path.filename();
    writer(staged);
    if (!publishOutputFile(staged, path, overwrite, protected_sources))
        throw WriteError(WriteError::Reason::Other,
                         Message("output already exists: %s", path.u8string()));
}

std::error_code flushToDisk(const std::filesystem::path &path) {
#ifdef _WIN32
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return {static_cast<int>(GetLastError()), std::system_category()};
    const bool flushed = FlushFileBuffers(file);
    const auto failure = GetLastError();
    CloseHandle(file);
    if (flushed || failure == ERROR_INVALID_FUNCTION)
        return {};
    return {static_cast<int>(failure), std::system_category()};
#else
    const int descriptor = open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (descriptor < 0)
        return {errno, std::generic_category()};
#ifdef __APPLE__
    int result = fcntl(descriptor, F_FULLFSYNC);
    if (result != 0)
        result = fsync(descriptor);
#else
    const int result = fsync(descriptor);
#endif
    const int failure = errno;
    close(descriptor);
    if (result == 0 || failure == EINVAL)
        return {};
    return {failure, std::generic_category()};
#endif
}

std::filesystem::path uniqueOutputDirectory(const std::filesystem::path &wanted) {
    for (std::size_t attempt = 0;; ++attempt) {
        const auto candidate = detail::numberedPath(wanted, attempt);
        std::error_code error;
        if (std::filesystem::create_directory(candidate, error))
            return candidate;
        if (error && error != std::errc::file_exists)
            throwOperationError(Message("cannot reserve output directory"), wanted.parent_path(),
                                error, candidate);
    }
}

std::filesystem::path writeDiagnosticImage(const std::filesystem::path &folder,
                                           const std::filesystem::path &source,
                                           const std::string &artifact_name, const cv::Mat &pixels,
                                           const std::vector<int> &encoding_parameters) {
    return writeDiagnostic(folder, source, artifact_name, [&](const auto &temporary) {
        std::vector<unsigned char> encoded;
        if (!cv::imencode(temporary.extension().u8string(), pixels, encoded, encoding_parameters))
            throw WriteError(WriteError::Reason::Other, Message("cannot encode diagnostic image"));
        writeBytesFile(temporary, reinterpret_cast<const char *>(encoded.data()), encoded.size());
    });
}
std::filesystem::path writeDiagnosticText(const std::filesystem::path &folder,
                                          const std::filesystem::path &source,
                                          const std::string &artifact_name,
                                          const std::string &text) {
    return writeDiagnostic(folder, source, artifact_name,
                           [&](const auto &temporary) { writeTextFile(temporary, text); });
}
void publishDiagnostics(const std::filesystem::path &staged,
                        const std::filesystem::path &destination) {
    for (const auto &entry : std::filesystem::recursive_directory_iterator(staged)) {
        const auto target = destination / entry.path().lexically_relative(staged);
        if (entry.is_directory()) {
            std::filesystem::create_directories(target);
        } else if (entry.is_regular_file()) {
            std::filesystem::create_directories(target.parent_path());
            writeOutputFile(
                target,
                [&](const auto &temporary) { std::filesystem::copy_file(entry.path(), temporary); },
                false);
        }
    }
}
void writeFileWhole(const std::filesystem::path &path, const std::string &text) {
    writeOutputFile(path, [&](const auto &temporary) { writeTextFile(temporary, text); });
}

void writeTiffRowsUnpublished(const std::filesystem::path &path, cv::Size size,
                              const ImageMetadata &metadata,
                              const std::function<cv::Mat(int, int)> &rows, int channels) {
    if (size.width <= 0 || size.height <= 0)
        throw std::invalid_argument("output TIFF dimensions must be positive");
#ifndef TIFFLIB_MAJOR_VERSION
    std::lock_guard<std::recursive_mutex> codec_lock(legacyCodecMutex);
#endif
    if (channels != 3 && channels != 4)
        throw std::invalid_argument("output TIFFs have three or four channels");
    if (size.width > maximum_export_side || size.height > maximum_export_side)
        throw ExportTooLarge();
    const auto raw_bytes = static_cast<uint64_t>(size.width) * size.height * channels;
    const char *mode =
        raw_bytes * 3 / 2 + (uint64_t{64} << 20) > std::numeric_limits<uint32_t>::max() ? "w8"
                                                                                        : "w";
    errno = 0;
    auto *raw = openTiff(path, mode);
    if (!raw)
        throwFileWriteError(errno, path, Message("cannot write output: %s", path.u8string()));
    Tiff owner(raw, TIFFClose);
    const auto discard = [&] {
        owner.reset();
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    };
    setOutputLayout(raw, size, channels);
    const auto rows_per_strip = static_cast<int>(TIFFDefaultStripSize(raw, 0));
    TIFFSetField(raw, TIFFTAG_ROWSPERSTRIP, rows_per_strip);
    if (metadata.x_dpi > 0 && metadata.y_dpi > 0) {
        TIFFSetField(raw, TIFFTAG_RESOLUTIONUNIT, RESUNIT_INCH);
        TIFFSetField(raw, TIFFTAG_XRESOLUTION, metadata.x_dpi);
        TIFFSetField(raw, TIFFTAG_YRESOLUTION, metadata.y_dpi);
    }
    if (!metadata.icc.empty())
        TIFFSetField(raw, TIFFTAG_ICCPROFILE, static_cast<uint32_t>(metadata.icc.size()),
                     metadata.icc.data());
    const auto plan = detail::tiffWorkPlan(size.width, size.height, channels, rows_per_strip, 8);
    const auto encodeBlock = [&](const cv::Mat &bgr, int row) {
        StripEncoder encoder(size, channels, static_cast<uint32_t>(rows_per_strip), mode);
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, channels == 4 ? cv::COLOR_BGRA2RGBA : cv::COLOR_BGR2RGB);
        std::vector<std::vector<unsigned char>> strips;
        for (int y = 0; y < rgb.rows; y += rows_per_strip)
            strips.push_back(
                encoder.encode(static_cast<uint32_t>((row + y) / rows_per_strip),
                               rgb.rowRange(y, std::min(y + rows_per_strip, rgb.rows))));
        return strips;
    };
    const auto renderBlock = [&](int row) {
        const int count = std::min(plan.block_rows, size.height - row);
        cv::Mat block = rows(row, count);
        if (block.size() != cv::Size(size.width, count) || block.type() != CV_8UC(channels))
            throw std::runtime_error("invalid output strip");
        return block;
    };
    uint32_t next_strip = 0;
    const auto writeStrips = [&](const std::vector<std::vector<unsigned char>> &strips) {
        for (const auto &strip : strips) {
            errno = 0;
            if (TIFFWriteRawStrip(raw, next_strip++, const_cast<unsigned char *>(strip.data()),
                                  static_cast<tmsize_t>(strip.size())) < 0)
                throwFileWriteError(errno, path, Message("failed writing TIFF pixels"));
        }
    };
    struct Block {
        cv::Mat bgr;
        std::vector<std::vector<unsigned char>> strips;
        std::exception_ptr failure;
        tbb::task_group compression;
    };
    std::deque<Block> blocks;
    const auto writeFirst = [&] {
        auto &block = blocks.front();
        block.compression.wait();
        if (block.failure)
            std::rethrow_exception(block.failure);
        writeStrips(block.strips);
        blocks.pop_front();
    };
    detail::runIsolated([&] {
        try {
            for (int row = 0; row < size.height; row += plan.block_rows) {
                if (blocks.size() >= plan.in_flight)
                    writeFirst();
                auto &block = blocks.emplace_back();
                block.bgr = renderBlock(row);
                block.compression.run([&block, &encodeBlock, row] {
                    try {
                        block.strips = encodeBlock(block.bgr, row);
                    } catch (...) {
                        block.failure = std::current_exception();
                    }
                    block.bgr.release();
                });
            }
            while (!blocks.empty())
                writeFirst();
        } catch (...) {
            for (auto &block : blocks)
                block.compression.wait();
            discard();
            throw;
        }
    });
    errno = 0;
    if (!TIFFFlush(raw)) {
        const int error_number = errno;
        discard();
        throwFileWriteError(error_number, path,
                            Message("failed writing TIFF: %s", path.u8string()));
    }
}

void writeTiffRows(const std::filesystem::path &path, cv::Size size, const ImageMetadata &metadata,
                   const std::function<cv::Mat(int, int)> &rows, int channels) {
    writeOutputFile(path, [&](const auto &temporary) {
        writeTiffRowsUnpublished(temporary, size, metadata, rows, channels);
    });
}

void writeTiff(const std::filesystem::path &path, const cv::Mat &bgr,
               const ImageMetadata &metadata) {
    writeTiffRows(
        path, bgr.size(), metadata,
        [&](int row, int count) { return bgr.rowRange(row, row + count); }, bgr.channels());
}
} // namespace dewarper
