#include "../src/gui/reveal_files.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using dewarper::gui::filesByFolder;
using dewarper::gui::filesToShow;

namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

fs::path touch(const fs::path &file) {
    fs::create_directories(file.parent_path());
    std::ofstream(file) << "page";
    return file;
}

void checkOneFolder(const fs::path &root) {
    const std::vector<fs::path> files{touch(root / "one/a_a.tif"), touch(root / "one/a_b.tif"),
                                      touch(root / "one/b.tif")};
    const auto folders = filesByFolder(files);
    require(folders.size() == 1 && folders[0].files == files,
            "three files of one folder did not make one folder of three files");
    require(filesToShow(folders, 5, false) == std::vector<fs::path>{files.front()},
            "one folder's files asked for more than one window");
    require(filesToShow(folders, 5, true) == files, "Finder was not given the folder's files");
}

void checkTwoFolders(const fs::path &root) {
    const auto x = touch(root / "two/one/x.tif"), y = touch(root / "two/other/y.tif"),
               z = touch(root / "two/one/z.tif");
    const auto w = touch(root / "two/one/w.tif");
    const auto spelled = root / "two/one/./w.tif";
    std::vector<fs::path> files{x, y, z, root / "two/one/missing.tif", x, spelled};
    std::error_code error;
    bool linked = false;
#ifndef _WIN32
    fs::create_directory_symlink(root / "two/one", root / "two/link", error);
    linked = !error || fs::exists(root / "two/link");
    if (linked)
        files.push_back(root / "two/link/z.tif");
#endif
    const auto folders = filesByFolder(files);
    require(folders.size() == 2,
            "files of two folders made " + std::to_string(folders.size()) + " folders");
    require(folders[0].folder == x.parent_path() && folders[1].folder == y.parent_path(),
            "the folders are not in the order of their first files");
    require(folders[0].files.size() == 3 + (linked ? 1 : 0) && folders[1].files == std::vector{y},
            "a folder's files were lost, repeated or put in the other folder");
    require(folders[0].files[2] == spelled, "another spelling of a folder's file was dropped");
    require(filesToShow(folders, 5, false) == std::vector<fs::path>{x, y},
            "two folders were not given one file each");
    (void)w;
}

void checkAtMostFive(const fs::path &root) {
    std::vector<fs::path> files;
    for (int folder = 0; folder < 7; ++folder)
        for (const char *name : {"p_a.tif", "p_b.tif"})
            files.push_back(touch(root / "seven" / std::to_string(folder) / name));
    const auto folders = filesByFolder(files);
    require(folders.size() == 7, "seven folders were not seven");
    const auto shown = filesToShow(folders, 5, false);
    require(shown.size() == 5 && shown.front() == files[0] && shown.back() == files[8],
            "seven folders did not open the first five once each");
    require(filesToShow(folders, 5, true).size() == 10,
            "Finder was not given the files of the first five folders");
    require(filesByFolder({root / "seven/none.tif"}).empty(), "a missing file made a folder");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const fs::path root =
            argc > 1 ? fs::u8path(argv[1]) : fs::temp_directory_path() / "dewarper-reveal-files";
        checkOneFolder(root);
        checkTwoFolders(root);
        checkAtMostFive(root);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "reveal files: " << error.what() << '\n';
        return 1;
    }
}
