#include "model_data.hpp"
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <climits>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <mutex>
#include <vector>

namespace dewarper::detail::models {
namespace {
struct Registered {
    std::mutex mutex;
    std::vector<EmbeddedModel> models;
};
Registered &registered() {
    static Registered value;
    return value;
}

std::filesystem::path bundleFolder() {
#ifdef __APPLE__
    CFBundleRef bundle = CFBundleGetMainBundle();
    if (!bundle || !CFBundleGetIdentifier(bundle))
        return {};
    CFURLRef resources = CFBundleCopyResourcesDirectoryURL(bundle);
    if (!resources)
        return {};
    char path[PATH_MAX];
    const bool found = CFURLGetFileSystemRepresentation(resources, true,
                                                        reinterpret_cast<UInt8 *>(path), PATH_MAX);
    CFRelease(resources);
    if (!found)
        return {};
    auto folder = std::filesystem::u8path(path) / "models";
    std::error_code error;
    return std::filesystem::is_directory(folder, error) ? folder : std::filesystem::path();
#else
    return {};
#endif
}

std::filesystem::path installedFolder() {
#if defined(__linux__)
    std::error_code error;
    const auto program = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error)
        return {};
    auto folder = program.parent_path().parent_path() / "share/dewarper/models";
    return std::filesystem::is_directory(folder, error) ? folder : std::filesystem::path();
#elif defined(_WIN32)
    std::wstring program(32768, L'\0');
    program.resize(GetModuleFileNameW(nullptr, program.data(), static_cast<DWORD>(program.size())));
    if (program.empty())
        return {};
    auto folder = std::filesystem::path(program).parent_path() / L"models";
    std::error_code error;
    return std::filesystem::is_directory(folder, error) ? folder : std::filesystem::path();
#else
    return {};
#endif
}
} // namespace

void registerEmbeddedModels(const EmbeddedModel *models, std::size_t count) {
    auto &[mutex, list] = registered();
    std::lock_guard<std::mutex> lock(mutex);
    list.insert(list.end(), models, models + count);
}

ModelData embeddedModel(const std::string &name) {
    auto &[mutex, list] = registered();
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto &model : list)
        if (name == model.name)
            return {model.data, model.size};
    return {};
}

std::filesystem::path carriedFolder() {
    if (auto bundled = bundleFolder(); !bundled.empty())
        return bundled;
    return installedFolder();
}
} // namespace dewarper::detail::models
