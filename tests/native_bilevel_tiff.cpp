#include "dewarper/image_io.hpp"
#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
cv::Mat page(cv::Size size) {
    cv::Mat ink(size, CV_8U, cv::Scalar(0));
    for (int row = 0; row < 12; ++row)
        cv::putText(ink, "Bilevel " + std::to_string(row), {20, 40 + row * 45},
                    cv::FONT_HERSHEY_SIMPLEX, 1.1, cv::Scalar(255), 2);
    cv::rectangle(ink, {5, 5}, {size.width - 6, size.height - 6}, cv::Scalar(255), 1);
    ink.at<unsigned char>(size.height - 1, size.width - 1) = 1;
    return ink;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-bilevel-tiff";
        fs::create_directories(folder);
        for (const cv::Size size : {cv::Size(517, 593), cv::Size(1, 1), cv::Size(9, 3)}) {
            const auto ink = size.area() > 100 ? page(size) : cv::Mat(size, CV_8U, cv::Scalar(7));
            cv::Mat expected = ink != 0;
            const auto strip = encodeGroup4(ink);
            require(!strip.empty(), "no Group 4 data");
            require(cv::norm(decodeGroup4(strip, size), expected, cv::NORM_INF) == 0,
                    "Group 4 data does not decode to its page");

            const auto path = folder / ("page-" + std::to_string(size.width) + ".tif");
            writeBilevelTiff(path, ink, {600, 400, {}, {}});
            const std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(
                TIFFOpen(path.string().c_str(), "r"), TIFFClose);
            require(tiff != nullptr, "the bilevel TIFF does not open");
            uint16_t compression = 0, photometric = 0, bits = 0;
            uint32_t strips = TIFFNumberOfStrips(tiff.get());
            float x_dpi = 0, y_dpi = 0;
            TIFFGetField(tiff.get(), TIFFTAG_COMPRESSION, &compression);
            TIFFGetField(tiff.get(), TIFFTAG_PHOTOMETRIC, &photometric);
            TIFFGetField(tiff.get(), TIFFTAG_BITSPERSAMPLE, &bits);
            TIFFGetField(tiff.get(), TIFFTAG_XRESOLUTION, &x_dpi);
            TIFFGetField(tiff.get(), TIFFTAG_YRESOLUTION, &y_dpi);
            require(compression == COMPRESSION_CCITTFAX4 && photometric == PHOTOMETRIC_MINISWHITE &&
                        bits == 1 && strips == 1,
                    "the bilevel TIFF is not one min-is-white Group 4 strip");
            require(x_dpi == 600 && y_dpi == 400, "the bilevel TIFF lost its resolution");
            std::vector<unsigned char> raw(TIFFStripSize(tiff.get()) * 4 + 64);
            const auto length = TIFFReadRawStrip(tiff.get(), 0, raw.data(), tmsize_t(raw.size()));
            raw.resize(length > 0 ? std::size_t(length) : 0);
            require(raw == strip, "the TIFF's strip is not the encoded Group 4 data");

            const auto read = readImage(path, 0, 0);
            cv::Mat gray;
            cv::cvtColor(read.bgr, gray, cv::COLOR_BGR2GRAY);
            require(read.bgr.size() == size && cv::norm(gray < 128, expected, cv::NORM_INF) == 0,
                    "the bilevel TIFF does not read back as its page");
        }
        bool refused = false;
        try {
            encodeGroup4(cv::Mat(4, 4, CV_8UC3));
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "a colour page was encoded as Group 4");
        std::cout << "bilevel TIFFs round-trip\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "bilevel TIFF check failed: " << error.what() << '\n';
        return 1;
    }
}
