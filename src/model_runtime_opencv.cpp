#include "model_runtime.hpp"
#if DEWARPER_ML
#include <opencv2/dnn.hpp>
#endif
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>

#ifndef DEWARPER_MODELS_DIR
#define DEWARPER_MODELS_DIR ""
#endif

namespace dewarper::detail::models {
std::filesystem::path folder() {
#if DEWARPER_ML
#ifdef _WIN32
    if (const wchar_t *named = _wgetenv(L"DEWARPER_MODELS"))
        return std::filesystem::path(named);
#else
    if (const char *named = std::getenv("DEWARPER_MODELS"))
        return std::filesystem::u8path(named);
#endif
    return std::filesystem::u8path(DEWARPER_MODELS_DIR);
#else
    return {};
#endif
}

#if DEWARPER_ML
namespace {
class OpenCvNetwork : public Network {
  public:
    explicit OpenCvNetwork(cv::dnn::Net net) : net_(std::move(net)) {}
    std::vector<cv::Mat> run(const std::vector<std::pair<std::string, cv::Mat>> &inputs,
                             const std::vector<std::string> &outputs) override {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            for (const auto &[name, tensor] : inputs)
                net_.setInput(tensor, name);
            const auto names = net_.getUnconnectedOutLayersNames();
            std::vector<cv::Mat> produced;
            net_.forward(produced, names);
            std::vector<cv::Mat> result;
            if (outputs.empty()) {
                for (const auto &output : produced)
                    result.push_back(output.clone());
                return result;
            }
            for (const auto &name : outputs) {
                const auto at = std::find(names.begin(), names.end(), name);
                if (at == names.end())
                    throw std::runtime_error("the network has no output " + name);
                result.push_back(produced[static_cast<std::size_t>(at - names.begin())].clone());
            }
            return result;
        } catch (const cv::Exception &error) {
            throw std::runtime_error(error.what());
        }
    }

  private:
    std::mutex mutex_;
    cv::dnn::Net net_;
};
LoadedNetwork load(const std::string &name) {
    LoadedNetwork loaded;
    const auto where = folder();
    if (where.empty()) {
        loaded.error = "no models folder";
        loaded.wanted = false;
        return loaded;
    }
    const auto path = where / (name + ".onnx");
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        loaded.error = "missing " + path.u8string();
        return loaded;
    }
    try {
        auto net = cv::dnn::readNetFromONNX(path.u8string(), cv::dnn::ENGINE_NEW);
        if (net.empty())
            loaded.error = "empty network " + path.u8string();
        else
            loaded.network = std::make_shared<OpenCvNetwork>(std::move(net));
    } catch (const cv::Exception &exception) {
        loaded.error = "cannot load " + path.u8string() + ": " + exception.what();
    }
    return loaded;
}
} // namespace

const LoadedNetwork &network(const std::string &name) {
    static std::mutex mutex;
    static std::map<std::string, LoadedNetwork> networks;
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = networks.find(name);
    if (found != networks.end())
        return found->second;
    return networks.emplace(name, load(name)).first->second;
}
#else
const LoadedNetwork &network(const std::string &) {
    static const LoadedNetwork none{nullptr,
                                    "built without a network runtime (OpenCV's dnn module)"};
    return none;
}
#endif
} // namespace dewarper::detail::models
