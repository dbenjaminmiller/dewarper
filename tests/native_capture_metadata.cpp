#include "dewarper/image_io.hpp"
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

struct Field {
    std::uint16_t tag, type;
    std::uint32_t count;
    std::vector<unsigned char> data;
};

class Writer {
  public:
    explicit Writer(bool little) : little_(little) {}
    std::vector<unsigned char> bytes;
    void word(std::uint32_t value) { number(value, 2); }
    void longword(std::uint32_t value) { number(value, 4); }
    std::vector<unsigned char> words(std::initializer_list<int> values) const {
        Writer out(little_);
        for (const int value : values)
            out.word(static_cast<std::uint32_t>(value));
        return out.bytes;
    }
    std::vector<unsigned char> longwords(std::initializer_list<std::int64_t> values) const {
        Writer out(little_);
        for (const auto value : values)
            out.longword(static_cast<std::uint32_t>(value));
        return out.bytes;
    }
    static std::vector<unsigned char> text(const std::string &value) {
        std::vector<unsigned char> out(value.begin(), value.end());
        out.push_back(0);
        return out;
    }
    std::vector<std::size_t> directory(const std::vector<Field> &fields, std::size_t shift = 0) {
        const auto data = bytes.size() + 2 + 12 * fields.size() + 4;
        word(static_cast<std::uint32_t>(fields.size()));
        std::vector<unsigned char> tail;
        std::vector<std::size_t> positions;
        for (const auto &field : fields) {
            word(field.tag);
            word(field.type);
            longword(field.count);
            if (field.data.size() <= 4) {
                positions.push_back(bytes.size());
                auto inline_value = field.data;
                inline_value.resize(4);
                bytes.insert(bytes.end(), inline_value.begin(), inline_value.end());
            } else {
                positions.push_back(data + tail.size());
                longword(static_cast<std::uint32_t>(data + tail.size() + shift));
                tail.insert(tail.end(), field.data.begin(), field.data.end());
                if (tail.size() % 2)
                    tail.push_back(0);
            }
        }
        longword(0);
        bytes.insert(bytes.end(), tail.begin(), tail.end());
        return positions;
    }
    std::size_t size() const { return bytes.size(); }

  private:
    void number(std::uint32_t value, int size) {
        for (int i = 0; i < size; ++i)
            bytes.push_back(
                static_cast<unsigned char>(value >> (8 * (little_ ? i : size - 1 - i)) & 0xff));
    }
    bool little_;
};

using Notes = std::vector<unsigned char> (*)(std::size_t);

std::vector<unsigned char> exifBlob(bool little, const std::string &make, Notes notes) {
    std::size_t at = 0;
    for (;;) {
        Writer out(little);
        out.bytes = {static_cast<unsigned char>(little ? 'I' : 'M'),
                     static_cast<unsigned char>(little ? 'I' : 'M')};
        out.word(42);
        out.longword(8);
        const auto exif_offset = 8 + 2 + 12 * 5 + 4 + 32;
        out.directory({{0x010f, 2, std::uint32_t(make.size() + 1), Writer::text(make)},
                       {0x0110, 2, 7, Writer::text("Camera")},
                       {0x0112, 3, 1, out.words({6})},
                       {0x0131, 2, 9, Writer::text("Software")},
                       {0x8769, 4, 1, out.longwords({exif_offset})}});
        out.bytes.resize(exif_offset);
        const auto note = notes(at);
        const auto positions = out.directory({{0x9003, 2, 20, Writer::text("2026:05:01 13:22:15")},
                                              {0x9291, 2, 4, Writer::text("482")},
                                              {0x9206, 5, 1, out.longwords({1, 2})},
                                              {0x920a, 5, 1, out.longwords({28, 1})},
                                              {0xa300, 7, 1, {3}},
                                              {0xa404, 5, 1, out.longwords({3, 2})},
                                              {0xa405, 3, 1, out.words({24})},
                                              {0xa434, 2, 5, Writer::text("Lens")},
                                              {0x927c, 7, std::uint32_t(note.size()), note}});
        if (positions.back() == at)
            return out.bytes;
        at = positions.back();
    }
}

std::vector<unsigned char> appleNotes(std::size_t) {
    Writer notes(false);
    notes.bytes = {'A', 'p', 'p', 'l', 'e', ' ', 'i', 'O', 'S', 0, 0, 1, 'M', 'M'};
    notes.directory({{0x0007, 9, 1, notes.longwords({1})},
                     {0x0008, 10, 3, notes.longwords({3761, 135790, -10452, 90563, -1, 1})},
                     {0x002f, 9, 1, notes.longwords({195})},
                     {0x0038, 9, 1, notes.longwords({21})},
                     {0x003d, 9, 1, notes.longwords({100})}});
    return notes.bytes;
}

std::vector<unsigned char> canonNotes(std::size_t at) {
    Writer notes(true);
    std::vector<int> file(22, 0);
    file[20] = 53;
    file[21] = 50;
    Writer words(true);
    for (const int value : file)
        words.word(static_cast<std::uint32_t>(value));
    notes.directory(
        {{0x0026, 3, 6, notes.words({12, 0, 1, 1, 8192, 5464})}, {0x0093, 3, 22, words.bytes}}, at);
    return notes.bytes;
}

fs::path jpegWith(const fs::path &path, const std::vector<unsigned char> &exif) {
    std::vector<unsigned char> encoded;
    cv::imencode(".jpg", cv::Mat(16, 24, CV_8UC3, cv::Scalar(120, 130, 140)), encoded);
    std::vector<unsigned char> app1 = {0xff, 0xe1, 0, 0, 'E', 'x', 'i', 'f', 0, 0};
    app1.insert(app1.end(), exif.begin(), exif.end());
    const auto length = app1.size() - 2;
    app1[2] = static_cast<unsigned char>(length >> 8);
    app1[3] = static_cast<unsigned char>(length & 0xff);
    encoded.insert(encoded.begin() + 2, app1.begin(), app1.end());
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char *>(encoded.data()), std::streamsize(encoded.size()));
    return path;
}

void checkCommon(const CaptureMetadata &metadata, const std::string &make) {
    require(metadata.make == make && metadata.model == "Camera" &&
                metadata.software == "Software" && metadata.lens == "Lens",
            make + ": names are wrong");
    require(metadata.captured == "2026:05:01 13:22:15" && metadata.captured_subseconds == "482",
            make + ": the capture time is wrong");
    require(metadata.orientation == 6 && metadata.file_source == 3, make + ": tags are wrong");
    require(metadata.focal_length == 28. && metadata.focal_length_35mm == 24. &&
                metadata.digital_zoom == 1.5 && metadata.subject_distance == .5,
            make + ": numbers are wrong");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder = argc > 1 ? fs::u8path(argv[1])
                                         : fs::temp_directory_path() / "dewarper-capture-metadata";
        fs::create_directories(folder);
        const auto apple_exif = exifBlob(false, "Apple", appleNotes);
        for (const auto &path : {jpegWith(folder / "apple.jpg", apple_exif)}) {
            const auto metadata = readCaptureMetadata(path);
            checkCommon(metadata, "Apple");
            require(metadata.focus_position == 195. && metadata.measured_depth == 21. &&
                        metadata.focus_confidence == 100. && metadata.focus_stable == true,
                    "Apple focus notes are wrong");
            require(metadata.acceleration &&
                        std::abs((*metadata.acceleration)[0] - 3761. / 135790) < 1e-12 &&
                        std::abs((*metadata.acceleration)[1] + 10452. / 90563) < 1e-12 &&
                        (*metadata.acceleration)[2] == -1.,
                    "Apple acceleration is wrong");
            require(!metadata.sensor_size && !metadata.focus_distance_far,
                    "Apple notes were read as Canon's");
        }

        const auto canon_exif = exifBlob(true, "Canon", canonNotes);
        const auto tiff = folder / "canon.tif";
        std::ofstream(tiff, std::ios::binary)
            .write(reinterpret_cast<const char *>(canon_exif.data()),
                   std::streamsize(canon_exif.size()));
        for (const auto &path : {jpegWith(folder / "canon.jpg", canon_exif), tiff}) {
            const auto metadata = readCaptureMetadata(path);
            checkCommon(metadata, "Canon");
            require(metadata.sensor_size == cv::Size(8192, 5464), "Canon image size is wrong");
            require(metadata.focus_distance_far == .53 && metadata.focus_distance_near == .5,
                    "Canon focus distances are wrong");
            require(!metadata.focus_position && !metadata.acceleration,
                    "Canon notes were read as Apple's");
        }

        const auto plain = folder / "plain.png";
        cv::imwrite(plain.string(), cv::Mat(8, 8, CV_8UC3, cv::Scalar::all(200)));
        const auto none = readCaptureMetadata(plain);
        require(none.make.empty() && !none.focal_length, "a plain image has capture metadata");
        std::cout << "capture metadata and maker notes read\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "capture-metadata check failed: " << error.what() << '\n';
        return 1;
    }
}
