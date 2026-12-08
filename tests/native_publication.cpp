#include "dewarper/image_io.hpp"
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::string contents(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
void put(const fs::path &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    if (!out)
        throw std::runtime_error("fixture write failed");
}
std::vector<std::string> names(const fs::path &folder) {
    std::vector<std::string> found;
    for (const auto &entry : fs::directory_iterator(folder))
        found.push_back(entry.path().filename().u8string());
    std::sort(found.begin(), found.end());
    return found;
}

void checkPublication(const fs::path &folder, const std::string &refused) {
    setenv("DEWARPER_TEST_REFUSE", refused.c_str(), 1);
    const bool links = refused.find("link") == std::string::npos;
    fs::create_directories(folder);
    const auto probe = folder / "probe";
    put(probe, "probe");
    errno = 0;
    require(renamex_np(probe.c_str(), (folder / "probe-2").c_str(), RENAME_EXCL) != 0 &&
                errno == ENOTSUP,
            refused + ": a no-replace rename was not refused");
    std::error_code error;
    fs::create_hard_link(probe, folder / "probe-link", error);
    require(links ? !error : error == std::errc::not_supported,
            refused + (links ? ": a hard link was refused" : ": a hard link was not refused"));
    fs::remove(probe);
    fs::remove(folder / "probe-link");
    const auto page = folder / "page.dewarped.tif";
    writeOutputFile(page, [](const auto &temporary) { put(temporary, "first"); }, false);
    require(contents(page) == "first", refused + ": a file was not published");
    bool kept = false;
    try {
        writeOutputFile(page, [](const auto &temporary) { put(temporary, "second"); }, false);
    } catch (const WriteError &) {
        kept = contents(page) == "first";
    }
    require(kept, refused + ": a file was published over another");
    const auto report = writeDiagnosticText(folder, "page.tif", "report.json", "one");
    const auto numbered = writeDiagnosticText(folder, "page.tif", "report.json", "two");
    require(report.filename() == "page.tif.report.json" &&
                numbered.filename() == "page.tif.report-2.json" && contents(report) == "one" &&
                contents(numbered) == "two",
            refused + ": a taken name was not numbered past");
    const auto contested = folder / "contested.tif";
    std::atomic<int> winners{0}, refusals{0};
    std::vector<std::thread> writers;
    for (int i = 0; i < 8; ++i)
        writers.emplace_back([&, i] {
            try {
                writeOutputFile(
                    contested,
                    [&](const auto &temporary) { put(temporary, std::string(5000, 'a' + i)); },
                    false);
                ++winners;
            } catch (const WriteError &) {
                ++refusals;
            }
        });
    for (auto &writer : writers)
        writer.join();
    const auto won = contents(contested);
    require(winners == 1 && refusals == 7 && won.size() == 5000 &&
                won == std::string(5000, won.front()),
            refused + ": not exactly one writer of a name won it whole");
    writeOutputFile(page, [](const auto &temporary) { put(temporary, "replaced"); }, true);
    require(contents(page) == "replaced", refused + ": a file was not replaced when asked");
    require(names(folder) == std::vector<std::string>{"contested.tif", "page.dewarped.tif",
                                                      "page.tif.report-2.json",
                                                      "page.tif.report.json"},
            refused + ": the publications left other files");
}

void checkFailedClaim(const fs::path &folder) {
    setenv("DEWARPER_TEST_REFUSE", "rename-excl,link,replace", 1);
    fs::create_directories(folder);
    bool failed = false;
    try {
        writeOutputFile(
            folder / "lost.tif", [](const auto &temporary) { put(temporary, "lost"); }, false);
    } catch (const WriteError &) {
        failed = true;
    }
    require(failed, "a publication whose file could not take its name succeeded");
    require(names(folder).empty(), "a failed publication left a file");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (!dlsym(RTLD_DEFAULT, "dewarper_exfat_like_volume")) {
            std::cout << "SKIP: run with tests/exfat_like_volume.cpp's library in "
                         "DYLD_INSERT_LIBRARIES (ctest does)\n";
            return 77;
        }
        require(argc == 2, "usage: dewarper-publication-check SCRATCH-DIRECTORY");
        fs::create_directories(fs::u8path(argv[1]));
        const auto root = uniqueOutputDirectory(fs::u8path(argv[1]) / "publication");
        checkPublication(root / "without-exclusive-rename", "rename-excl");
        checkPublication(root / "without-links", "rename-excl,link");
        checkFailedClaim(root / "failed-claim");
        unsetenv("DEWARPER_TEST_REFUSE");
        std::cout << "Publication without a no-replace rename or hard links passed\n";
        return 0;
    } catch (const std::exception &error) {
        unsetenv("DEWARPER_TEST_REFUSE");
        std::cerr << error.what() << '\n';
        return 1;
    }
}
