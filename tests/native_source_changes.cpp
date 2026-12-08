#include "dewarper/project_batch.hpp"
#include "../src/pipeline_internal.hpp"
#include "../src/source_stamp.hpp"
#include "../src/gui/preview_context.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <thread>
#include <utility>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/xattr.h>
#endif

using namespace dewarper;
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool identical(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
}
std::string fileText(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
void writeText(const fs::path &path, const std::string &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out)
        throw std::runtime_error("a fixture could not be written");
}
bool refused(const std::function<void()> &work, const std::string &text = "changed") {
    try {
        work();
    } catch (const std::exception &error) {
        return std::string(error.what()).find(text) != std::string::npos;
    }
    return false;
}

cv::Mat pattern(cv::Size size, int seed) {
    cv::Mat pixels(size, CV_8UC3);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
            pixels.at<cv::Vec3b>(y, x) = {static_cast<unsigned char>((x * 3 + seed) % 256),
                                          static_cast<unsigned char>((y * 5 + seed * 7) % 256),
                                          static_cast<unsigned char>((x + y + seed * 13) % 256)};
    cv::rectangle(pixels, {3, 3, size.width / 4, size.height / 5}, cv::Scalar(20, 30, 200),
                  cv::FILLED);
    return pixels;
}

std::string littleEndian(std::uint32_t value, int bytes) {
    std::string text;
    for (int i = 0; i < bytes; ++i)
        text.push_back(static_cast<char>((value >> (8 * i)) & 0xff));
    return text;
}
std::string jpegSegment(unsigned char marker, const std::string &payload) {
    const auto length = payload.size() + 2;
    require(length <= 0xffff, "a JPEG segment is too long");
    return std::string{'\xff', static_cast<char>(marker), static_cast<char>(length >> 8),
                       static_cast<char>(length & 0xff)} +
           payload;
}
struct JpegMetadata {
    int orientation = 1;
    std::string description, title, comment;
};
std::string exifPayload(const JpegMetadata &metadata) {
    const auto description = metadata.description + '\0';
    require(description.size() > 4, "an EXIF description must not fit in its entry");
    const std::uint32_t data = 8 + 2 + 2 * 12 + 4;
    auto tiff = std::string("II*\0", 4) + littleEndian(8, 4) + littleEndian(2, 2);
    tiff += littleEndian(0x010e, 2) + littleEndian(2, 2) +
            littleEndian(static_cast<std::uint32_t>(description.size()), 4) + littleEndian(data, 4);
    tiff += littleEndian(0x0112, 2) + littleEndian(3, 2) + littleEndian(1, 4) +
            littleEndian(static_cast<std::uint32_t>(metadata.orientation), 2) + littleEndian(0, 2);
    tiff += littleEndian(0, 4) + description;
    return std::string("Exif\0\0", 6) + tiff;
}
std::string xmpPayload(const JpegMetadata &metadata) {
    return std::string("http://ns.adobe.com/xap/1.0/\0", 29) +
           "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF "
           "xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description "
           "xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title>" +
           metadata.title + "</dc:title></rdf:Description></rdf:RDF></x:xmpmeta>";
}
std::string withMetadata(const std::string &encoded, const JpegMetadata &metadata) {
    require(encoded.size() > 4 && static_cast<unsigned char>(encoded[0]) == 0xff &&
                static_cast<unsigned char>(encoded[1]) == 0xd8,
            "the JPEG fixture is not a JPEG");
    std::string head = encoded.substr(0, 2), tail;
    std::size_t at = 2;
    while (at + 4 <= encoded.size()) {
        const auto marker = static_cast<unsigned char>(encoded[at + 1]);
        if (static_cast<unsigned char>(encoded[at]) != 0xff || marker == 0xda) {
            tail += encoded.substr(at);
            break;
        }
        const std::size_t length = (std::size_t(static_cast<unsigned char>(encoded[at + 2])) << 8) |
                                   static_cast<unsigned char>(encoded[at + 3]);
        const auto segment = encoded.substr(at, 2 + length);
        if (marker == 0xe0)
            head += segment;
        else if (marker != 0xe1 && marker != 0xfe)
            tail += segment;
        at += 2 + length;
    }
    return head + jpegSegment(0xe1, exifPayload(metadata)) +
           jpegSegment(0xe1, xmpPayload(metadata)) + jpegSegment(0xfe, metadata.comment) + tail;
}
std::string jpegOf(const cv::Mat &pixels) {
    std::vector<unsigned char> encoded;
    require(cv::imencode(".jpg", pixels, encoded, {cv::IMWRITE_JPEG_QUALITY, 92}),
            "the JPEG fixture could not be encoded");
    return {encoded.begin(), encoded.end()};
}

void writeTiffFrames(const fs::path &path, const std::vector<cv::Mat> &frames,
                     const std::string &description, float dpi, int orientation = 1) {
#ifdef _WIN32
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(TIFFOpenW(path.c_str(), "w"), TIFFClose);
#else
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tiff(TIFFOpen(path.c_str(), "w"), TIFFClose);
#endif
    require(bool(tiff), "the TIFF fixture could not be written");
    for (const auto &frame : frames) {
        cv::Mat rgb;
        cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);
        TIFFSetField(tiff.get(), TIFFTAG_IMAGEWIDTH, uint32_t(rgb.cols));
        TIFFSetField(tiff.get(), TIFFTAG_IMAGELENGTH, uint32_t(rgb.rows));
        TIFFSetField(tiff.get(), TIFFTAG_SAMPLESPERPIXEL, 3);
        TIFFSetField(tiff.get(), TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tiff.get(), TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
        TIFFSetField(tiff.get(), TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tiff.get(), TIFFTAG_COMPRESSION, COMPRESSION_NONE);
        TIFFSetField(tiff.get(), TIFFTAG_ROWSPERSTRIP, uint32_t(rgb.rows));
        TIFFSetField(tiff.get(), TIFFTAG_ORIENTATION, orientation);
        TIFFSetField(tiff.get(), TIFFTAG_RESOLUTIONUNIT, RESUNIT_INCH);
        TIFFSetField(tiff.get(), TIFFTAG_XRESOLUTION, double(dpi));
        TIFFSetField(tiff.get(), TIFFTAG_YRESOLUTION, double(dpi));
        TIFFSetField(tiff.get(), TIFFTAG_IMAGEDESCRIPTION, description.c_str());
        for (int row = 0; row < rgb.rows; ++row)
            require(TIFFWriteScanline(tiff.get(), rgb.ptr(row), uint32_t(row), 0) == 1,
                    "a TIFF fixture row could not be written");
        require(TIFFWriteDirectory(tiff.get()) == 1, "a TIFF fixture frame could not be written");
    }
}

bool setAttribute(const fs::path &path, const std::string &value) {
#if defined(__APPLE__)
    return setxattr(path.c_str(), "org.dewarper.check", value.data(), value.size(), 0, 0) == 0;
#elif defined(__linux__)
    return setxattr(path.c_str(), "user.dewarper.check", value.data(), value.size(), 0) == 0;
#else
    (void)path;
    (void)value;
    return false;
#endif
}
bool attributeMovesStamp(const fs::path &path, const std::string &value) {
    const auto before = detail::sourceStamp(path);
    if (setAttribute(path, value) && detail::sourceStamp(path) != before)
        return true;
    static bool said = false;
    if (!std::exchange(said, true))
        std::cout << "note: extended attributes are not kept here, or setting one leaves a "
                     "file's stamp as it was: their checks are left out\n";
    return false;
}
void rewriteKeepingSizeAndDate(const fs::path &path, const std::function<void()> &rewrite) {
    const auto size = fs::file_size(path);
    const auto modified = fs::last_write_time(path);
    const auto before = detail::sourceStamp(path);
    for (int attempt = 0; attempt < 100; ++attempt) {
        rewrite();
        fs::last_write_time(path, modified);
        if (detail::sourceStamp(path) != before)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    require(fs::file_size(path) == size && fs::last_write_time(path) == modified &&
                detail::sourceStamp(path) != before,
            "a rewritten fixture did not keep its size and date, or its stamp did not change");
}

AnalysisOptions plainOptions() {
    AnalysisOptions options;
    options.music = false;
    options.page_count = 1;
    options.orientation = 0;
    return options;
}
std::shared_ptr<Document> corrected(const fs::path &path, std::size_t frame = 0) {
    auto document = std::make_shared<Document>(openDocument(path, plainOptions(), {}, frame));
    releasePixels(*document);
    return document;
}
cv::Mat reopenedPixels(const fs::path &path, std::size_t image = 0) {
    const auto project = loadProject(path);
    const auto &document = *project.images.at(image).document;
    verifyCorrectedSource(document);
    return sourceImage(document).bgr.clone();
}
const json &savedSource(const json &project, std::size_t image = 0) {
    return project.at("images").at(image).at("document").at("source");
}

void checkJpegMetadata(const fs::path &folder) {
    const auto path = folder / "metadata.jpg";
    const auto encoded = jpegOf(pattern({160, 120}, 1));
    const JpegMetadata first{1, "The first description", "The first title", "The first comment"};
    writeText(path, withMetadata(encoded, first));
    Project project;
    project.images.push_back({corrected(path), {}, 0});
    const auto expected = sourceImage(*project.images[0].document).bgr.clone();
    const auto project_path = folder / "metadata.dewarper";
    saveProject(project_path, project);
    const auto saved = readProjectJson(project_path);
    const auto original = fileContentsFingerprint(path);
    require(savedSource(saved).value("content_fingerprint_algorithm", "") == "fnv1a64-bgr8" &&
                savedSource(saved).value("content_fingerprint", "").size() == 16 &&
                savedSource(saved).value("fingerprint", "") == original &&
                !savedSource(saved).contains("verified_fingerprint"),
            "a project did not save the content its image was corrected from");

    const std::vector<std::pair<std::string, std::function<void()>>> edits = {
        {"a comment rewritten",
         [&] {
             auto metadata = first;
             metadata.comment = "Another comment, a good deal longer than the first one";
             writeText(path, withMetadata(encoded, metadata));
         }},
        {"its XMP rewritten",
         [&] {
             auto metadata = first;
             metadata.comment = "Another comment, a good deal longer than the first one";
             metadata.title = "A title from a cataloguing application";
             writeText(path, withMetadata(encoded, metadata));
         }},
        {"its EXIF description rewritten",
         [&] {
             auto metadata = first;
             metadata.description = "Described again";
             writeText(path, withMetadata(encoded, metadata));
         }},
        {"its modification time set",
         [&] { fs::last_write_time(path, fs::last_write_time(path) + std::chrono::seconds(2)); }},
        {"an extended attribute set", [&] { (void)attributeMovesStamp(path, "a tag"); }},
    };
    for (const auto &[edit, apply] : edits) {
        const auto bytes = fileContentsFingerprint(path);
        const auto stamp = detail::sourceStamp(path);
        apply();
        const bool segments = edit.find("rewritten") != std::string::npos;
        require(segments ? fileContentsFingerprint(path) != bytes
                         : fileContentsFingerprint(path) == bytes &&
                               (detail::sourceStamp(path) != stamp ||
                                edit.find("attribute") != std::string::npos),
                "the fixture for " + edit + " did not edit what it should");
        require(identical(reopenedPixels(project_path), expected),
                "a project image with " + edit + " was refused or decoded otherwise");
        setPixelMemoryBudget(0);
        require(identical(sourceImage(*project.images[0].document).bgr, expected),
                "a released image with " + edit + " was refused or decoded otherwise");
        setPixelMemoryBudget(std::size_t(2) << 30);
    }
    const auto opened = loadProject(project_path);
    (void)sourceImage(*opened.images[0].document);
    saveProject(project_path, opened);
    const auto resaved = readProjectJson(project_path);
    require(savedSource(resaved).value("fingerprint", "") == original &&
                savedSource(resaved).value("verified_fingerprint", "") ==
                    fileContentsFingerprint(path) &&
                savedSource(resaved).value("content_fingerprint", "") ==
                    savedSource(saved).value("content_fingerprint", ""),
            "a project saved after a metadata edit lost what its image was corrected from");
    require(identical(reopenedPixels(project_path), expected),
            "a project saved after a metadata edit refused its image");

    for (const int orientation : {3, 6}) {
        auto turned = first;
        turned.orientation = orientation;
        writeText(path, withMetadata(encoded, turned));
        require(refused([&] { (void)reopenedPixels(project_path); }),
                "an image turned by its EXIF orientation was not refused");
    }
    writeText(path, withMetadata(encoded, first));
    require(identical(reopenedPixels(project_path), expected),
            "an image turned back was not taken again");

    const auto other_pixels = jpegOf(pattern({160, 120}, 2));
    writeText(path, withMetadata(other_pixels, first));
    require(refused([&] { (void)reopenedPixels(project_path); }, "has changed since"),
            "a JPEG of other pixels was not refused");
    writeText(path, withMetadata(encoded, first));
}

void checkTiffTags(const fs::path &folder) {
    const auto path = folder / "tags.tif";
    const std::vector<cv::Mat> frames = {pattern({140, 100}, 3), pattern({140, 100}, 4)};
    writeTiffFrames(path, frames, "Scanned on the first day", 300);
    Project project;
    for (const std::size_t frame : {0, 1})
        project.images.push_back({corrected(path, frame), {}, 0});
    const auto project_path = folder / "tags.dewarper";
    saveProject(project_path, project);
    const auto decoded = [&](std::size_t image) { return reopenedPixels(project_path, image); };
    for (std::size_t image : {0, 1})
        require(identical(decoded(image), frames[image]), "a TIFF frame was decoded otherwise");

    writeTiffFrames(path, frames, "Described again, at greater length than before", 300);
    writeTiffFrames(path, frames, "Described again, at greater length than before", 600);
    for (std::size_t image : {0, 1})
        require(identical(decoded(image), frames[image]),
                "a TIFF frame whose tags alone changed was refused");

    auto retouched = frames;
    cv::rectangle(retouched[1], {60, 40, 8, 8}, cv::Scalar::all(0), cv::FILLED);
    rewriteKeepingSizeAndDate(path, [&] {
        writeTiffFrames(path, retouched, "Described again, at greater length than before", 600);
    });
    require(identical(decoded(0), frames[0]),
            "a TIFF frame whose pixels were kept was refused when another's changed");
    require(refused([&] { (void)decoded(1); }, "has changed since"),
            "a TIFF frame with other pixels of the same size and date was not refused");

    writeTiffFrames(path, frames, "Described again, at greater length than before", 600, 3);
    for (std::size_t image : {0, 1})
        require(refused([&] { (void)decoded(image); }),
                "a TIFF frame turned by its orientation tag was not refused");
    writeTiffFrames(path, frames, "Scanned on the first day", 300);
}

void withoutContent(json &source) {
    for (const char *key :
         {"content_fingerprint", "content_fingerprint_algorithm", "verified_fingerprint"})
        source.erase(key);
}
void saveOlderProject(const fs::path &path, const Project &project) {
    saveProject(path, project);
    auto older = readProjectJson(path);
    for (auto &image : older.at("images")) {
        withoutContent(image["document"]["source"]);
        for (const char *mode : {"one", "two"})
            if (image.contains("modes") && !image["modes"][mode].is_null())
                withoutContent(image["modes"][mode]["document"]["source"]);
    }
    if (older.contains("active_source"))
        withoutContent(older["active_source"]);
    writeProjectJson(path, older);
}
bool sourceContentKnown(const Document &document) {
    const auto known = detail::sourceFingerprints(document);
    return known && known->content.size() == 16;
}
bool saysApparentlyChanged(const std::vector<Message> &warnings, const std::string &name) {
    return warnings.size() == 1 && warnings[0].subject() == name &&
           warnings[0].english() == "Image apparently changed. Automatically recorrected.";
}

void checkOlderProjects(const fs::path &folder) {
    const auto root = folder / "older";
    fs::remove_all(root);
    fs::create_directories(root);
    const auto path = root / "older.jpg";
    const auto encoded = jpegOf(pattern({150, 110}, 5));
    const JpegMetadata first{1, "An older description", "An older title", "An older comment"};
    writeText(path, withMetadata(encoded, first));
    Project project;
    auto analysis = plainOptions();
    analysis.analysis_size = 2048;
    project.images.push_back({std::make_shared<Document>(openDocument(path, analysis)), {}, 0});
    require(!sourceMayApparentlyChange(*project.images[0].document),
            "a correction whose pixels are in memory may have apparently changed");
    releasePixels(*project.images[0].document);
    require(!sourceMayApparentlyChange(*project.images[0].document),
            "a correction that records its source's content may have apparently changed");
    project.images[0].renderOptions(0).crop = "loose";
    const auto expected = sourceImage(*project.images[0].document).bgr.clone();
    const auto project_path = root / "older.dewarper";
    saveOlderProject(project_path, project);
    const auto older = readProjectJson(project_path);
    const auto open = [&](ProjectGeometryValidation validation) {
        return loadProject(project_path, {}, {}, {}, validation);
    };

    {
        const auto opened = open(ProjectGeometryValidation::Eager);
        require(opened.images.size() == 1 && opened.load_warnings.empty() &&
                    !sourceContentKnown(*opened.images[0].document),
                "an older project's unchanged image did not open as it was");
        require(identical(sourceImage(*opened.images[0].document).bgr, expected) &&
                    sourceContentKnown(*opened.images[0].document),
                "an older project's unchanged image did not gain its content fingerprint");
    }

    auto metadata = first;
    metadata.comment = "Edited after the project was saved by an earlier release";
    writeText(path, withMetadata(encoded, metadata));
    const auto edited = fileContentsFingerprint(path);
    {
        const auto opened = open(ProjectGeometryValidation::Eager);
        require(opened.images.size() == 1 && opened.load_warnings.empty() &&
                    opened.apparently_changed == 0 && opened.corrections_lost == 0 &&
                    sourceContentKnown(*opened.images[0].document) &&
                    correctedFromFingerprint(*opened.images[0].document) == edited,
                "an older project's metadata-edited image was not kept as it was at once");
        require(identical(sourceImage(*opened.images[0].document).bgr, expected),
                "an older project's metadata-edited image decoded otherwise");
        saveProject(project_path, opened);
        const auto resaved = savedSource(readProjectJson(project_path));
        require(resaved.value("content_fingerprint", "").size() == 16 &&
                    resaved.value("fingerprint", "") == edited,
                "an older project kept as it was did not record its image's content");
        metadata.title = "Retitled since";
        writeText(path, withMetadata(encoded, metadata));
        require(identical(reopenedPixels(project_path), expected),
                "a project kept as it was refused a later metadata edit");
    }
    metadata.comment = "Edited again, before the project was opened";
    writeText(path, withMetadata(encoded, metadata));
    writeProjectJson(project_path, older);
    {
        const auto opened = open(ProjectGeometryValidation::OnUse);
        require(opened.images.size() == 1 && opened.load_warnings.empty() &&
                    !sourceContentKnown(*opened.images[0].document) &&
                    sourceMayApparentlyChange(*opened.images[0].document),
                "an older project opened for use read its image's source");
        verifyCorrectedSource(*opened.images[0].document);
        require(sourceContentKnown(*opened.images[0].document) &&
                    !sourceMayApparentlyChange(*opened.images[0].document) &&
                    identical(sourceImage(*opened.images[0].document).bgr, expected),
                "an older project's metadata-edited image was not kept on first use");
    }

    const auto turned = [&] {
        auto sideways = first;
        sideways.orientation = 6;
        writeText(path, withMetadata(encoded, sideways));
    };
    const auto resized = [&] {
        writeText(path, withMetadata(jpegOf(pattern({150, 120}, 5)), first));
    };
    for (const auto &change : {std::function<void()>(turned), std::function<void()>(resized)}) {
        change();
        writeProjectJson(project_path, older);
        BatchProject eager(open(ProjectGeometryValidation::Eager));
        require(eager.images.empty() && eager.pending_images.size() == 1 &&
                    eager.apparently_changed == 1 && eager.corrections_lost == 0 &&
                    saysApparentlyChanged(eager.load_warnings, "older.jpg"),
                "an older project's changed image was not corrected again with its warning");
        const auto &waiting = eager.pending_images[0];
        require(waiting.inspected && waiting.applied_settings &&
                    draftAnalysis(*waiting.applied_settings).analysis_size == 2048 &&
                    waiting.crop_mode == cropModeIndex("loose"),
                "an older project's changed image waits without its settings");

        BatchProject lazy(open(ProjectGeometryValidation::OnUse));
        require(lazy.images.size() == 1 && lazy.load_warnings.empty(),
                "an older project opened for use read its image's source");
        bool apparently_changed = false;
        try {
            (void)sourceImage(*lazy.images[0].document);
        } catch (const SourceApparentlyChanged &) {
            apparently_changed = true;
        }
        require(apparently_changed && sourceMayApparentlyChange(*lazy.images[0].document),
                "an older project's changed image was decoded");
        returnToWaiting(lazy, 0);
        require(lazy.images.empty() && lazy.pending_images.size() == 1 &&
                    pendingImageJson(lazy.pending_images[0]) == pendingImageJson(waiting),
                "an image whose source changed on first use waits otherwise than at opening");
    }

    const auto tiff = root / "older.tif";
    const std::vector<cv::Mat> frames = {pattern({140, 100}, 6), pattern({140, 100}, 7)};
    writeTiffFrames(tiff, frames, "Two frames", 300);
    Project framed;
    framed.images.push_back({corrected(tiff, 1), {}, 0});
    saveOlderProject(project_path, framed);
    writeTiffFrames(tiff, {frames[0]}, "One frame left", 300);
    const BatchProject gone(open(ProjectGeometryValidation::Eager));
    require(gone.images.empty() && gone.pending_images.size() == 1 &&
                gone.pending_images[0].frame == 1 &&
                saysApparentlyChanged(gone.load_warnings, "older.tif"),
            "an older project's image of a frame gone was not corrected again");

    writeText(path, withMetadata(encoded, first));
    const auto session_path = root / "older-session.dewarper";
    saveSession(session_path, openDocument(path, plainOptions()));
    auto session = readProjectJson(session_path);
    withoutContent(session["source"]);
    writeProjectJson(session_path, session);
    resized();
    const BatchProject from_session(loadProject(session_path));
    require(from_session.images.empty() && from_session.pending_images.size() == 1 &&
                saysApparentlyChanged(from_session.load_warnings, "older.jpg"),
            "an older session's changed image was not corrected again");
    writeText(path, withMetadata(encoded, first));
}

void writeOlderBatchProjects(const fs::path &folder) {
    for (const auto *name : {"older-kept", "older-changed"}) {
        const auto root = folder / name;
        fs::remove_all(root);
        fs::create_directories(root);
        const auto path = root / "older.jpg";
        const auto encoded = jpegOf(pattern({300, 220}, 8));
        writeText(path, withMetadata(encoded, {1, "Saved by an earlier release", "", "A"}));
        Project project;
        project.images.push_back({corrected(path), {}, 0});
        saveOlderProject(root / "older.dewarper", project);
        writeText(path,
                  std::string(name) == "older-kept"
                      ? withMetadata(encoded, {1, "Its metadata edited since", "", "B"})
                      : withMetadata(jpegOf(pattern({300, 240}, 8)), {1, "Another", "", "C"}));
    }
}

void checkSessions(const fs::path &folder) {
    const auto path = folder / "session.jpg";
    const auto encoded = jpegOf(pattern({128, 96}, 6));
    const JpegMetadata first{1, "A session's description", "A session's title", "A comment"};
    writeText(path, withMetadata(encoded, first));
    const auto document = openDocument(path, plainOptions());
    const auto session = folder / "session.dewarper";
    saveSession(session, document);
    auto metadata = first;
    metadata.title = "Retitled";
    writeText(path, withMetadata(encoded, metadata));
    require(identical(loadSession(session).image.bgr, document.image.bgr),
            "a session refused its image after a metadata edit");
    writeText(path, withMetadata(jpegOf(pattern({128, 96}, 7)), first));
    require(refused([&] { (void)loadSession(session); }),
            "a session took an image with other pixels");
}

void checkRelocation(const fs::path &folder) {
    const auto before = folder / "relocation-before", after = folder / "relocation-after",
               other = folder / "relocation-other";
    for (const auto &directory : {before, after, other}) {
        fs::remove_all(directory);
        fs::create_directories(directory);
    }
    const auto encoded = jpegOf(pattern({130, 90}, 8));
    const JpegMetadata first{1, "Photographed first", "A first title", "A first comment"};
    writeText(before / "moved.jpg", withMetadata(encoded, first));
    BatchProject project;
    project.images.push_back({corrected(before / "moved.jpg"), {}, 0});
    const auto project_path = folder / "relocation.dewarper";
    saveProject(project_path, project);
    fs::remove(before / "moved.jpg");
    auto metadata = first;
    metadata.description = "Copied by a cataloguing application";
    writeText(after / "moved.jpg", withMetadata(encoded, metadata));
    writeText(other / "moved.jpg", withMetadata(jpegOf(pattern({130, 90}, 9)), first));
    BatchProject reopened(loadProject(project_path));
    std::vector<Message> warnings;
    require(locateMissingSources(reopened, {other / "moved.jpg"}, warnings).empty() &&
                warnings.size() == 1,
            "a file of the same name with other pixels was taken for a missing source");
    warnings.clear();
    const auto relocations = locateMissingSources(reopened, {after / "moved.jpg"}, warnings);
    require(relocations.size() == 1 && warnings.empty(),
            "a copy with other metadata was not taken for its missing source");
    applyRelocations(reopened, relocations);
    require(identical(sourceImage(*reopened.images[0].document).bgr,
                      sourceImage(*project.images[0].document).bgr),
            "a relocated copy with other metadata did not decode as its source");
#ifndef _WIN32
    const auto shut = folder / "relocation-shut", found = folder / "relocation-found";
    for (const auto &directory : {shut, found}) {
        std::error_code ignored;
        fs::permissions(directory, fs::perms::owner_all, fs::perm_options::add, ignored);
        fs::remove_all(directory, ignored);
        fs::create_directories(directory);
    }
    BatchProject several;
    for (const auto *name : {"one.jpg", "two.jpg", "three.jpg"}) {
        writeText(before / name, withMetadata(encoded, first));
        several.images.push_back({corrected(before / name), {}, 0});
        writeText(found / name, withMetadata(encoded, first));
        fs::remove(before / name);
    }
    fs::rename(found / "one.jpg", shut / "one.jpg");
    fs::create_symlink(shut / "one.jpg", found / "one.jpg");
    fs::permissions(shut, fs::perms::none);
    fs::permissions(found / "two.jpg", fs::perms::none);
    const bool privileged = std::ifstream(found / "two.jpg").good();
    std::vector<SourceRelocation> located;
    std::string failure;
    warnings.clear();
    try {
        located = locateMissingSources(several, {found / "three.jpg"}, warnings);
    } catch (const std::exception &error) {
        failure = error.what();
    }
    fs::permissions(shut, fs::perms::owner_all);
    fs::permissions(found / "two.jpg", fs::perms::owner_read | fs::perms::owner_write);
    require(failure.empty(), "a file that could not be examined stopped the search");
    const auto said = [&](const std::string &name, const std::string &text) {
        return std::any_of(warnings.begin(), warnings.end(), [&](const Message &warning) {
            return warning.subject() == name && warning.english().find(text) != std::string::npos;
        });
    };
    require(privileged ? located.size() == 3
                       : located.size() == 1 && located[0].to.filename() == "three.jpg" &&
                             warnings.size() == 2 && said("one.jpg", "could not be examined") &&
                             said("two.jpg", "could not be read"),
            "the search did not go on past files it could not examine or read, or did not say "
            "so");
#endif
}

void checkGoneDuringCorrection(const fs::path &folder) {
    const auto root = folder / "gone-during-correction";
    fs::remove_all(root);
    fs::create_directories(root);
    const auto path = root / "ejected.jpg";
    writeText(path, jpegOf(pattern({160, 120}, 15)));
    const auto expected = detail::fileFingerprint(path);
    ImportSettings settings;
    settings.analysis = plainOptions();
    PipelineCallbacks callbacks;
    bool removed = false;
    callbacks.cancelled = [&] {
        if (!removed)
            removed = fs::remove(path);
        return false;
    };
    BatchProject project;
    project.images.push_back(correctImage(readImage(path, 0, 0), {path, 0}, settings, callbacks));
    require(removed && !fs::exists(path) && !project.images[0].document->pixel_store,
            "the photograph was not gone by the end of its correction");
    const auto saved = root / "ejected.dewarper";
    require(!refused([&] { saveProject(saved, project); }, ""),
            "a photograph gone during its correction could not be saved");
    require(readProjectJson(saved)["images"][0]["document"]["source"]["fingerprint"] == expected,
            "a photograph gone during its correction was saved with another fingerprint");
    const auto other = root / "unread.jpg";
    writeText(other, jpegOf(pattern({160, 120}, 16)));
    Document unread;
    unread.source_path = other;
    unread.image = readImage(other, 0, 0);
    fs::remove(other);
    require(refused([&] { saveSession(root / "unread.dewarper", unread); },
                    "The source file “unread.jpg” can no longer be found."),
            "a source gone when its fingerprint was needed was not named in the program's words");
}

void checkPreviewVerification(const fs::path &folder) {
    const auto root = folder / "previews";
    fs::remove_all(root);
    fs::create_directories(root);
    const auto jpeg = root / "preview.jpg";
    const auto encoded = jpegOf(pattern({160, 120}, 10));
    const JpegMetadata first{1, "Previewed first", "A title", "A comment"};
    writeText(jpeg, withMetadata(encoded, first));
    const auto image = corrected(jpeg);
    const auto tiff = root / "preview.tif";
    const std::vector<cv::Mat> frames = {pattern({140, 100}, 11), pattern({140, 100}, 12)};
    writeTiffFrames(tiff, frames, "Two frames", 300);
    const auto frame0 = corrected(tiff, 0), frame1 = corrected(tiff, 1);

    gui::PreviewDiskStore names;
    const auto project = root / ("verification-" + names.sessionIdentity() + ".dewarper");
    const auto reopen = [&] {
        auto context = std::make_unique<gui::PreviewContext>();
        context->setProject(project, true);
        return context;
    };
    const auto locate = [](gui::PreviewContext &context,
                           const std::shared_ptr<Document> &document) {
        return context.location(document, 0, {}, {1200, 1600}, {}).identity;
    };
    auto context = reopen();
    const auto original = locate(*context, image);
    auto metadata = first;
    metadata.comment = "Commented on since";
    writeText(jpeg, withMetadata(encoded, metadata));
    require(locate(*context, image) == original,
            "a preview's source with a metadata edit was refused or its previews disowned");
    context = reopen();
    require(locate(*context, image) == original,
            "a metadata edit verified before was refused in another session");

    const auto first_frame = locate(*context, frame0);
    (void)locate(*context, frame1);
    auto retouched = frames;
    cv::rectangle(retouched[1], {50, 30, 10, 10}, cv::Scalar::all(255), cv::FILLED);
    rewriteKeepingSizeAndDate(tiff, [&] { writeTiffFrames(tiff, retouched, "Two frames", 300); });
    for (int attempt = 0; attempt < 2; ++attempt) {
        context = reopen();
        require(locate(*context, frame0) == first_frame,
                "a frame whose pixels were kept was refused when another's changed");
        require(refused([&] { (void)locate(*context, frame1); }, "has changed since"),
                "a frame with other pixels was verified by its file's other frame");
    }
    writeText(jpeg, withMetadata(jpegOf(pattern({160, 120}, 13)), first));
    context = reopen();
    require(refused([&] { (void)locate(*context, image); }, "has changed since"),
            "a preview's source with other pixels was not refused");
}

void checkOlderPreviews(const fs::path &folder) {
    const auto root = folder / "older-previews";
    fs::remove_all(root);
    fs::create_directories(root);
    const auto path = root / "older.jpg";
    const auto encoded = jpegOf(pattern({160, 120}, 20));
    writeText(path, withMetadata(encoded, {1, "Previewed by an earlier release", "", "A"}));
    Project project;
    project.images.push_back({corrected(path), {}, 0});
    const auto project_path = root / "older.dewarper";
    saveOlderProject(project_path, project);
    const auto open = [&] {
        return loadProject(project_path, {}, {}, {}, ProjectGeometryValidation::OnUse);
    };
    gui::PreviewContext context;
    context.disk->suspend();
    const auto locate = [&](const std::shared_ptr<Document> &document) {
        return context.location(document, 0, {}, {1200, 1600}, {}).identity;
    };
    const auto opened = open();
    const auto &document = opened.images.at(0).document;
    const auto original = locate(document);
    writeText(path, withMetadata(encoded, {1, "Its metadata edited since", "", "B"}));
    require(locate(document) != original &&
                correctedFromFingerprint(*document) == fileContentsFingerprint(path) &&
                sourceContentKnown(*document),
            "an older project's metadata-edited image was refused, or kept the previews of the "
            "file it was");
    writeText(path, withMetadata(jpegOf(pattern({160, 130}, 20)), {1, "Another size", "", "C"}));
    bool apparently_changed = false;
    try {
        (void)locate(open().images.at(0).document);
    } catch (const SourceApparentlyChanged &) {
        apparently_changed = true;
    }
    require(apparently_changed, "an older project's image of another size was previewed");
}

void checkChangeWhileRead(const fs::path &folder) {
#if defined(__APPLE__) || defined(__linux__)
    const auto path = folder / "read-while-changed.png";
    const auto pixels = pattern({3000, 2000}, 14);
    cv::imwrite(path.string(), pixels);
    if (!attributeMovesStamp(path, "first"))
        return;
    auto document = std::make_shared<Document>();
    document->source_path = path;
    document->image = readImage(path, 0, 0);
    document->analysis_bgr = document->image.bgr;
    cv::cvtColor(document->image.bgr, document->gray, cv::COLOR_BGR2GRAY);
    releasePixels(*document);
    for (int attempt = 0; attempt < 6; ++attempt) {
        setPixelMemoryBudget(0);
        std::thread setter([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15 + 30 * attempt));
            setAttribute(path, "set while read " + std::to_string(attempt));
        });
        cv::Mat decoded;
        try {
            decoded = sourceImage(*document).bgr;
        } catch (...) {
            setter.join();
            throw;
        }
        setter.join();
        require(identical(decoded, pixels), "a source with an attribute set while it was read "
                                            "was refused or decoded otherwise");
    }
    setPixelMemoryBudget(std::size_t(2) << 30);
#else
    (void)folder;
#endif
}

void checkActiveImage(const fs::path &folder) {
    const auto root = folder / "active";
    fs::remove_all(root);
    fs::create_directories(root);
    Project project;
    for (const char *name : {"a.jpg", "b.jpg", "c.jpg"}) {
        writeText(root / name,
                  withMetadata(jpegOf(pattern({120, 90}, name[0])), {1, "An image", "", "A"}));
        project.images.push_back({corrected(root / name), {}, 0});
    }
    project.active_image = 1;
    const auto path = root / "active.dewarper";
    saveProject(path, project);
    const auto saved = readProjectJson(path);
    const auto &reference = saved.at("active_source");
    require(saved.value("active_image", 0) == 1 &&
                fs::u8path(reference.value("path", "")).filename() == "b.jpg" &&
                reference.value("content_fingerprint", "") ==
                    savedSource(saved, 1).value("content_fingerprint", "x"),
            "a project did not save its active image by its file and content");
    const auto activeAfter = [&](const std::function<void(json &)> &edit) {
        auto edited = saved;
        edit(edited);
        writeProjectJson(path, edited);
        return loadProject(path).active_image;
    };
    require(activeAfter([](json &) {}) == 1, "the active image was not kept");
    require(activeAfter([](json &edited) { edited["active_image"] = 0; }) == 1,
            "the saved index was taken over the image the project names");
    require(activeAfter([](json &edited) {
                edited.erase("active_source");
                edited["active_image"] = 2;
            }) == 2,
            "an older project's index was not taken");
    require(activeAfter([](json &edited) {
                edited.erase("active_source");
                edited["active_image"] = 7;
            }) == 0,
            "an index out of range did not open the project on its first image");
    require(activeAfter([](json &edited) {
                edited.erase("active_source");
                edited["active_image"] = "two";
            }) == 0,
            "an index of another type did not open the project on its first image");
    fs::rename(root / "b.jpg", root / "b-renamed.jpg");
    require(activeAfter([&](json &edited) {
                auto &source = edited["images"][1]["document"]["source"];
                source["absolute_path"] = (root / "b-renamed.jpg").generic_u8string();
                source["relative_path"] = "b-renamed.jpg";
                edited["active_image"] = 7;
            }) == 1,
            "a renamed active image was not found by its content");
    require(activeAfter([&](json &edited) {
                edited["active_source"]["path"] = (root / "elsewhere" / "c.jpg").generic_u8string();
            }) == 2,
            "a content matched won over a name matched");
    require(activeAfter([&](json &edited) {
                edited["active_source"] = {{"path", (root / "gone.jpg").generic_u8string()},
                                           {"frame", 0},
                                           {"content_fingerprint_algorithm", "fnv1a64-bgr8"},
                                           {"content_fingerprint", "0123456789abcdef"}};
                edited["active_image"] = 9;
            }) == 0,
            "a project naming no image of its own did not open on its first image");
    fs::rename(root / "b-renamed.jpg", root / "b.jpg");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path folder =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-source-changes";
        fs::create_directories(folder);
        if (argc > 2 && std::string(argv[2]) == "--older-projects") {
            writeOlderBatchProjects(folder);
            return 0;
        }
        checkJpegMetadata(folder);
        checkTiffTags(folder);
        checkOlderProjects(folder);
        checkSessions(folder);
        checkRelocation(folder);
        checkGoneDuringCorrection(folder);
        checkPreviewVerification(folder);
        checkOlderPreviews(folder);
        checkChangeWhileRead(folder);
        checkActiveImage(folder);
        std::cout << "source change checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "source change check: " << error.what() << '\n';
        return 1;
    }
}
