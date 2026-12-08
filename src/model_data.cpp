#include "model_data.hpp"
#include <cstring>

namespace dewarper::detail::models {
namespace {
struct Registered {
    const EmbeddedModel *models = nullptr;
    std::size_t count = 0;
};
Registered &registered() {
    static Registered value;
    return value;
}
} // namespace

void registerEmbeddedModels(const EmbeddedModel *models, std::size_t count) {
    registered() = {models, count};
}

ModelData embeddedModel(const std::string &name) {
    const auto &[models, count] = registered();
    for (std::size_t i = 0; i < count; ++i)
        if (name == models[i].name)
            return {models[i].data, models[i].size};
    return {};
}
} // namespace dewarper::detail::models
