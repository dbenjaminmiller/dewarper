#include "dewarper/image_io.hpp"
#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
std::vector<char> contents(const fs::path &path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void checkInvalidDimensions(const fs::path &folder) {
    const auto existing = folder / "invalid-size-existing.tif";
    const auto fresh = folder / "invalid-size-new.tif";
    writeFileWhole(existing, "preserved destination");
    fs::remove(fresh);
    const auto expected = contents(existing);
    for (const auto size : {cv::Size(0, 0), cv::Size(0, 10), cv::Size(10, 0), cv::Size(-1, 10),
                            cv::Size(10, -1), cv::Size(-1, -1)}) {
        for (const auto &path : {existing, fresh}) {
            bool refused = false, rendered = false;
            try {
                writeTiffRows(path, size, {}, [&](int, int) {
                    rendered = true;
                    return cv::Mat();
                });
            } catch (const std::invalid_argument &) {
                refused = true;
            }
            require(refused && !rendered, "invalid TIFF dimensions reached the row renderer");
            require(contents(existing) == expected && !fs::exists(fresh),
                    "invalid TIFF dimensions changed an output file");
        }
    }
}

void writeReference(const fs::path &path, const cv::Mat &bgr, const ImageMetadata &metadata) {
    TIFF *tiff = TIFFOpen(path.string().c_str(), "w");
    require(tiff != nullptr, "cannot open the reference TIFF");
    TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, bgr.cols);
    TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, bgr.rows);
    TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, bgr.channels());
    if (bgr.channels() == 4) {
        const uint16_t alpha = EXTRASAMPLE_UNASSALPHA;
        TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, 1, &alpha);
    }
    TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tiff, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tiff, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
    TIFFSetField(tiff, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
    TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, TIFFDefaultStripSize(tiff, 0));
    if (metadata.x_dpi > 0 && metadata.y_dpi > 0) {
        TIFFSetField(tiff, TIFFTAG_RESOLUTIONUNIT, RESUNIT_INCH);
        TIFFSetField(tiff, TIFFTAG_XRESOLUTION, metadata.x_dpi);
        TIFFSetField(tiff, TIFFTAG_YRESOLUTION, metadata.y_dpi);
    }
    if (!metadata.icc.empty())
        TIFFSetField(tiff, TIFFTAG_ICCPROFILE, static_cast<uint32_t>(metadata.icc.size()),
                     metadata.icc.data());
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, bgr.channels() == 4 ? cv::COLOR_BGRA2RGBA : cv::COLOR_BGR2RGB);
    for (int y = 0; y < rgb.rows; ++y)
        require(TIFFWriteScanline(tiff, rgb.ptr(y), static_cast<uint32_t>(y), 0) >= 0,
                "cannot write the reference TIFF");
    TIFFClose(tiff);
}

cv::Mat testImage(cv::Size size) {
    cv::Mat image(size, CV_8UC3);
    cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(256));
    for (int y = 0; y < size.height; ++y)
        for (int x = size.width / 2; x < size.width; ++x)
            image.at<cv::Vec3b>(y, x) = {static_cast<uchar>(x), static_cast<uchar>(y),
                                         static_cast<uchar>(x + y)};
    return image;
}

cv::Mat onWhite(const cv::Mat &samples, bool associated) {
    cv::Mat eight_bit = samples;
    if (samples.depth() == CV_16U) {
        eight_bit.create(samples.size(), CV_MAKETYPE(CV_8U, samples.channels()));
        for (int y = 0; y < samples.rows; ++y)
            for (int x = 0; x < samples.cols * samples.channels(); ++x)
                eight_bit.ptr<uchar>(y)[x] = static_cast<uchar>(samples.ptr<uint16_t>(y)[x] / 257);
    }
    const int channels = samples.channels();
    cv::Mat bgr(samples.size(), CV_8UC3);
    for (int y = 0; y < samples.rows; ++y)
        for (int x = 0; x < samples.cols; ++x) {
            const auto *pixel = eight_bit.ptr<uchar>(y) + x * channels;
            const int alpha = pixel[channels - 1];
            for (int channel = 0; channel < 3; ++channel) {
                const int value = pixel[channels == 2 ? 0 : 2 - channel];
                bgr.at<cv::Vec3b>(y, x)[channel] = static_cast<uchar>(
                    associated ? std::min(255, value + 255 - alpha)
                               : (value * alpha + 255 * (255 - alpha) + 127) / 255);
            }
        }
    return bgr;
}

cv::Mat alphaSamples(cv::Size size, int channels, int depth, bool associated) {
    cv::Mat samples(size, CV_MAKETYPE(depth, channels));
    cv::randu(samples, cv::Scalar::all(0), cv::Scalar::all(depth == CV_16U ? 65536 : 256));
    samples.row(0).setTo(cv::Scalar::all(0));
    samples.row(1).setTo(cv::Scalar::all(depth == CV_16U ? 65535 : 255));
    for (int y = 0; y < size.height && associated; ++y)
        for (int x = 0; x < size.width; ++x)
            for (int channel = 0; channel + 1 < channels; ++channel) {
                const auto at = x * channels;
                if (depth == CV_16U) {
                    auto *pixel = samples.ptr<uint16_t>(y) + at;
                    pixel[channel] = static_cast<uint16_t>(
                        std::lround(pixel[channel] * double(pixel[channels - 1]) / 65535));
                } else {
                    auto *pixel = samples.ptr<uchar>(y) + at;
                    pixel[channel] = static_cast<uchar>(
                        std::lround(pixel[channel] * double(pixel[channels - 1]) / 255));
                }
            }
    return samples;
}

void writeAlphaPages(const fs::path &path, const cv::Mat &samples, bool associated, bool tiled) {
    TIFF *tiff = TIFFOpen(path.string().c_str(), "w");
    require(tiff != nullptr, "cannot open an alpha fixture");
    const int channels = samples.channels();
    const auto sample_bytes = samples.elemSize1();
    for (int page = 0; page < 2; ++page) {
        TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, samples.cols);
        TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, samples.rows);
        TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, channels);
        const uint16_t alpha = associated ? EXTRASAMPLE_ASSOCALPHA : EXTRASAMPLE_UNASSALPHA;
        TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, 1, &alpha);
        TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, static_cast<int>(8 * sample_bytes));
        TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC,
                     channels == 2 ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
        TIFFSetField(tiff, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
        TIFFSetField(tiff, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
        if (!tiled) {
            TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, 8);
            for (int y = 0; y < samples.rows; ++y) {
                auto row = samples.row(y).clone();
                require(TIFFWriteScanline(tiff, row.data, static_cast<uint32_t>(y), 0) >= 0,
                        "cannot write an alpha fixture row");
            }
        } else {
            constexpr int side = 16;
            TIFFSetField(tiff, TIFFTAG_TILEWIDTH, side);
            TIFFSetField(tiff, TIFFTAG_TILELENGTH, side);
            std::vector<uchar> tile(static_cast<std::size_t>(TIFFTileSize(tiff)));
            const auto pixel_bytes = channels * sample_bytes;
            for (int top = 0; top < samples.rows; top += side)
                for (int left = 0; left < samples.cols; left += side) {
                    std::fill(tile.begin(), tile.end(), uchar(0));
                    for (int y = top; y < std::min(top + side, samples.rows); ++y)
                        std::copy_n(samples.ptr(y) + left * pixel_bytes,
                                    std::min(side, samples.cols - left) * pixel_bytes,
                                    tile.data() + (y - top) * side * pixel_bytes);
                    require(TIFFWriteTile(tiff, tile.data(), static_cast<uint32_t>(left),
                                          static_cast<uint32_t>(top), 0, 0) >= 0,
                            "cannot write an alpha fixture tile");
                }
        }
        require(TIFFWriteDirectory(tiff) == 1, "cannot finish an alpha fixture page");
    }
    TIFFClose(tiff);
}

void checkAlphaDecoding(const fs::path &folder) {
    {
        const cv::Size size(301, 77);
        cv::Mat alpha(size, CV_8U), bgra;
        cv::randu(alpha, 0, 256);
        cv::merge(std::vector<cv::Mat>{testImage(size), alpha}, bgra);
        const auto exported = folder / "transparent-export.tif";
        writeTiffRows(
            exported, size, {}, [&](int row, int count) { return bgra.rowRange(row, row + count); },
            4);
        cv::Mat rgba;
        cv::cvtColor(bgra, rgba, cv::COLOR_BGRA2RGBA);
        require(cv::norm(readImage(exported, 0, 0).bgr, onWhite(rgba, false), cv::NORM_INF) == 0,
                "a transparent export read again was not composited on white as it was written");
    }
    for (const int channels : {2, 4})
        for (const int depth : {CV_8U, CV_16U})
            for (const bool associated : {false, true})
                for (const bool tiled : {false, true}) {
                    if (tiled && depth == CV_16U)
                        continue;
                    const auto label = std::string(channels == 2 ? "grey" : "RGB") + "+" +
                                       (associated ? "associated" : "unassociated") + " alpha, " +
                                       (depth == CV_16U ? "16" : "8") + "-bit " +
                                       (tiled ? "tiles" : "strips");
                    const auto samples = alphaSamples({48, 37}, channels, depth, associated);
                    const auto path =
                        folder /
                        ("alpha-" + std::to_string(channels) + "-" + std::to_string(depth) + "-" +
                         std::to_string(associated) + "-" + std::to_string(tiled) + ".tif");
                    writeAlphaPages(path, samples, associated, tiled);
                    const auto expected = onWhite(samples, associated);
                    for (const std::size_t page : {0, 1}) {
                        const auto decoded = readImage(path, page, 0).bgr;
                        require(decoded.size() == expected.size() &&
                                    cv::norm(decoded, expected, cv::NORM_INF) == 0,
                                label + ", page " + std::to_string(page + 1) +
                                    ": not composited on white as its alpha says");
                    }
                }
}

void checkResolutionUnits(const fs::path &folder) {
    struct Case {
        const char *name;
        int unit;
        float resolution;
        double dpi;
    };
    const Case cases[] = {{"inch", RESUNIT_INCH, 300, 300},
                          {"centimetre", RESUNIT_CENTIMETER, 100, 254},
                          {"default", -1, 150, 150},
                          {"none", RESUNIT_NONE, 72, 0},
                          {"none-1", RESUNIT_NONE, 1, 0}};
    const cv::Mat pixels(4, 6, CV_8UC3, cv::Scalar(30, 140, 220));
    for (const auto &item : cases) {
        const auto path = folder / (std::string("resolution-") + item.name + ".tif");
        TIFF *tiff = TIFFOpen(path.string().c_str(), "w");
        require(tiff != nullptr, "cannot open a resolution fixture");
        TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, pixels.cols);
        TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, pixels.rows);
        TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, 3);
        TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
        TIFFSetField(tiff, TIFFTAG_ROWSPERSTRIP, pixels.rows);
        if (item.unit >= 0)
            TIFFSetField(tiff, TIFFTAG_RESOLUTIONUNIT, item.unit);
        TIFFSetField(tiff, TIFFTAG_XRESOLUTION, item.resolution);
        TIFFSetField(tiff, TIFFTAG_YRESOLUTION, item.resolution);
        cv::Mat rgb;
        cv::cvtColor(pixels, rgb, cv::COLOR_BGR2RGB);
        for (int y = 0; y < rgb.rows; ++y)
            require(TIFFWriteScanline(tiff, rgb.ptr(y), static_cast<uint32_t>(y), 0) >= 0,
                    "cannot write a resolution fixture");
        TIFFClose(tiff);
        const auto decoded = readImage(path, 0, 0);
        require(std::abs(decoded.metadata.x_dpi - item.dpi) < 1e-3 &&
                    std::abs(decoded.metadata.y_dpi - item.dpi) < 1e-3,
                std::string("resolution ") + item.name + ": read as " +
                    std::to_string(decoded.metadata.x_dpi) + " dpi");
        const auto exported = folder / (std::string("resolution-") + item.name + "-export.tif");
        writeTiff(exported, decoded.bgr, decoded.metadata);
        TIFF *written = TIFFOpen(exported.string().c_str(), "r");
        require(written != nullptr, "cannot read a resolution export");
        float x_resolution = 0;
        const bool recorded = TIFFGetField(written, TIFFTAG_XRESOLUTION, &x_resolution) != 0;
        TIFFClose(written);
        require(recorded == (item.dpi > 0) &&
                    (!recorded || std::abs(x_resolution - item.dpi) < 1e-3),
                std::string("resolution ") + item.name + ": exported as another resolution");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder = argc > 1 ? fs::u8path(argv[1])
                                         : fs::temp_directory_path() / "dewarper-tiff-writer-check";
        fs::create_directories(folder);
        checkInvalidDimensions(folder);
        checkAlphaDecoding(folder);
        checkResolutionUnits(folder);
        ImageMetadata metadata;
        metadata.x_dpi = metadata.y_dpi = 300;
        metadata.icc.assign(560, 7);
        for (const cv::Size size : {cv::Size(5000, 300), cv::Size(700, 523), cv::Size(60, 1000),
                                    cv::Size(9, 5), cv::Size(3000, 2), cv::Size(1, 1)}) {
            const auto label = std::to_string(size.width) + "x" + std::to_string(size.height);
            const cv::Mat image = testImage(size);
            const auto expected = folder / (label + "-reference.tif");
            const auto actual = folder / (label + ".tif");
            writeReference(expected, image, metadata);
            writeTiff(actual, image, metadata);
            require(contents(actual) == contents(expected), label + ": differs from libtiff");
            cv::Mat wider(size.height, size.width + 3, CV_8UC3, cv::Scalar::all(9));
            image.copyTo(wider.colRange(2, 2 + size.width));
            const auto view = folder / (label + "-view.tif");
            writeTiffRows(view, size, metadata, [&](int row, int count) {
                return wider(cv::Rect(2, row, size.width, count));
            });
            require(contents(view) == contents(expected), label + ": views differ from libtiff");
            const auto decoded = readImage(actual);
            require(cv::norm(decoded.bgr, image, cv::NORM_INF) == 0, label + ": pixels changed");
        }
        for (const cv::Size size : {cv::Size(700, 523), cv::Size(9, 5), cv::Size(1, 1)}) {
            const auto label = std::to_string(size.width) + "x" + std::to_string(size.height);
            cv::Mat alpha(size, CV_8U), image;
            cv::randu(alpha, 0, 256);
            cv::merge(std::vector<cv::Mat>{testImage(size), alpha}, image);
            const auto expected = folder / (label + "-rgba-reference.tif");
            const auto actual = folder / (label + "-rgba.tif");
            writeReference(expected, image, metadata);
            writeTiffRows(
                actual, size, metadata,
                [&](int row, int count) { return image.rowRange(row, row + count); }, 4);
            require(contents(actual) == contents(expected), label + ": RGBA differs from libtiff");
            cv::Mat stored(size, CV_8UC4), expected_rgba;
            {
                TIFF *tiff = TIFFOpen(actual.string().c_str(), "r");
                require(tiff != nullptr, label + ": cannot read the RGBA TIFF");
                for (int y = 0; y < size.height; ++y)
                    require(TIFFReadScanline(tiff, stored.ptr(y), static_cast<uint32_t>(y)) >= 0,
                            label + ": cannot read an RGBA row");
                TIFFClose(tiff);
            }
            cv::cvtColor(image, expected_rgba, cv::COLOR_BGRA2RGBA);
            require(cv::norm(stored, expected_rgba, cv::NORM_INF) == 0,
                    label + ": RGBA pixels changed");
            bool refused = false;
            try {
                writeTiffRows(actual, size, metadata,
                              [&](int row, int count) { return image.rowRange(row, row + count); });
            } catch (const std::runtime_error &) {
                refused = true;
            }
            require(refused, label + ": BGRA rows written as an RGB TIFF");
        }
        const auto failed = folder / "failed.tif";
        const cv::Mat image = testImage({800, 400});
        bool reported = false;
        try {
            writeTiffRows(failed, image.size(), metadata, [&](int row, int count) {
                if (row >= 200)
                    throw std::runtime_error("cancelled");
                return image.rowRange(row, row + count);
            });
        } catch (const std::runtime_error &error) {
            reported = std::string(error.what()) == "cancelled";
        }
        require(reported, "a failed write did not report its failure");
        require(!fs::exists(failed), "a failed write left a file");
#ifndef _WIN32
        const auto locked = folder / "locked";
        fs::create_directories(locked);
        fs::permissions(locked, fs::perms::owner_all);
        fs::remove(locked / "refused.tif");
        fs::permissions(locked, fs::perms::owner_read | fs::perms::owner_exec);
        bool refused = false;
        try {
            writeTiff(locked / "refused.tif", image, metadata);
        } catch (const WriteError &error) {
            refused = error.reason() == WriteError::Reason::NoPermission;
        }
        fs::permissions(locked, fs::perms::owner_all);
        require(refused, "a write without permission was not reported as such");
        require(!fs::exists(locked / "refused.tif"), "a refused write left a file");
        const auto saved = locked / "project.dewarper";
        writeFileWhole(saved, "first");
        writeFileWhole(saved, "second");
        fs::permissions(locked, fs::perms::owner_read | fs::perms::owner_exec);
        bool kept = false;
        try {
            writeFileWhole(saved, "third");
        } catch (const WriteError &error) {
            kept = error.reason() == WriteError::Reason::NoPermission;
        }
        fs::permissions(locked, fs::perms::owner_all);
        require(kept && contents(saved) == std::vector<char>{'s', 'e', 'c', 'o', 'n', 'd'} &&
                    !fs::exists(locked / "project.dewarper.saving"),
                "a refused whole-file write did not leave the old file as it was");
#endif
        std::cout << "TIFF writer checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "TIFF writer check failed: " << error.what() << '\n';
        return 1;
    }
}
