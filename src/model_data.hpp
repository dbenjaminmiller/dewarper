#pragma once
#include <cstddef>
#include <filesystem>
#include <string>

namespace dewarper::detail::models {
struct ModelData {
    const unsigned char *data = nullptr;
    std::size_t size = 0;
};
ModelData embeddedModel(const std::string &name);

struct EmbeddedModel {
    const char *name;
    const unsigned char *data;
    std::size_t size;
};
void registerEmbeddedModels(const EmbeddedModel *models, std::size_t count);

std::filesystem::path carriedFolder();
} // namespace dewarper::detail::models
