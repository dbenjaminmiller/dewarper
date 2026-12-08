#include "../src/gpu_analysis.hpp"
#include "../src/gpu_device.hpp"
#include "../src/model_runtime.hpp"
#include "dewarper/pipeline.hpp"
#include <opencv2/core.hpp>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace dewarper;

namespace {
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
bool same(const cv::Mat &a, const cv::Mat &b) {
    return a.total() == b.total() && a.type() == b.type() && a.isContinuous() && b.isContinuous() &&
           std::equal(a.datastart, a.dataend, b.datastart);
}
fs::path fixture(const char *program) {
    const char *configured = std::getenv("DEWARPER_TEST_WORK");
    const auto work = configured && *configured
                          ? fs::u8path(configured)
                          : fs::absolute(fs::u8path(program)).parent_path() / "checks";
    return work / "synthetic/flat_perspective/input.tif";
}

class Workers {
  public:
    void start(const std::string &name, std::function<cv::Mat()> work) {
        const auto expected = work();
        auto &runs = runs_.emplace_back(std::make_unique<std::atomic<int>>(0));
        threads_.emplace_back([this, name, work = std::move(work), expected, &runs = *runs] {
            try {
                while (!stop_) {
                    require(same(work(), expected), name + ": another result after a switch");
                    ++runs;
                }
            } catch (const std::exception &error) {
                std::lock_guard<std::mutex> lock(mutex_);
                failure_ = error.what();
                failed_ = true;
            }
        });
    }
    void waitForEach() {
        std::vector<int> before;
        for (const auto &runs : runs_)
            before.push_back(*runs);
        for (std::size_t i = 0; i < runs_.size(); ++i)
            while (!failed_ && *runs_[i] < before[i] + 2)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    void finish() {
        stop_ = true;
        for (auto &thread : threads_)
            thread.join();
        threads_.clear();
        require(!failed_, failure_);
        for (const auto &runs : runs_)
            std::cout << "  " << *runs << " runs\n";
    }
    ~Workers() {
        stop_ = true;
        for (auto &thread : threads_)
            thread.join();
    }

  private:
    std::atomic<bool> stop_{false}, failed_{false};
    std::mutex mutex_;
    std::string failure_;
    std::vector<std::unique_ptr<std::atomic<int>>> runs_;
    std::vector<std::thread> threads_;
};

void check(const char *program) {
    const auto path = fixture(program);
    require(fs::exists(path), "generate the fixtures (tests/make_physical_fixtures.py) first");
    const auto document = openDocument(path);
    const auto source = sourceImage(document).bgr;
    const auto canvas = planCanvas(document, 0, {});
    const auto projection = detail::preparedProjection(document, 0);
    const auto render = [&] {
        return detail::GpuRender(source, *projection, document.analysis_scale, canvas)
            .rows(0, canvas.size.height);
    };
    cv::Mat gray(1500, 1100, CV_8U);
    cv::randu(gray, 0, 256);
    const auto blur = [&] {
        cv::Mat blurred;
        require(detail::gpu::gaussianBlur(gray, blurred, {}, 12, 12, cv::BORDER_REFLECT_101),
                "the GPU does not blur");
        return blurred;
    };
    const std::vector<int> shape{1, 3, 256, 256};
    cv::Mat input(shape, CV_32F);
    cv::randu(input, 0, 1);
    const auto &model = detail::models::network("docaligner-lcnet100");
    const auto run = [&] { return model.network->run({{"img", input}}).front(); };

    const auto gpus = listGpus();
    require(!gpus.empty() && gpus.front().rank == 0, "the GPU in use is not listed");
    for (const auto &gpu : gpus)
        std::cout << "  listed: " << gpu.name << " [" << gpu.id << "]\n";
    const auto description = gpuStatus().description.english();

    const std::weak_ptr<detail::Gpu> first = detail::currentGpu();
    detail::GpuRender before(source, *projection, document.analysis_scale, canvas);
    const auto expected = before.rows(0, canvas.size.height);

    Workers workers;
    workers.start("render", render);
    workers.start("blur", blur);
    if (model.network) {
        setGpuAnalysis(false);
        const auto cpu = run();
        setGpuAnalysis(true);
        require(!same(run(), cpu) || std::getenv("DEWARPER_GPU_SOFTWARE"),
                "the CPU ran the model, not the GPU");
        workers.start("model", run);
    } else
        std::cout << "  (no models here: " << model.error << ")\n";
    const std::string choices[] = {gpus.front().id, "missing", ""};
    for (int round = 0; round < 12; ++round) {
        const auto start = std::chrono::steady_clock::now();
        chooseGpu(choices[round % 3]);
        const std::chrono::duration<double, std::milli> took =
            std::chrono::steady_clock::now() - start;
        std::cout << "  switched in " << took.count() << " ms\n";
        if (round % 4 == 3)
            continue;
        prepareGpu();
        workers.waitForEach();
        require(gpuStatus().available && gpuStatus().description.english() == description,
                "after a switch: " + gpuStatus().description.english());
    }
    workers.finish();
    require(!first.expired(), "a render's device closed before the render");
    require(same(before.rows(0, canvas.size.height), expected),
            "a render begun before the switches changed");
}
} // namespace

int main(int, char **argv) {
    int result = 0;
    try {
        setGpuAnalysis(true);
        const auto status = gpuStatus();
        if (!status.available) {
            std::cout << "No GPU here (" << status.description.english() << "): skipped.\n";
            return 77;
        }
        std::cout << "GPU: " << status.description.english() << "\n";
        const std::weak_ptr<detail::Gpu> first = detail::currentGpu();
        check(argv[0]);
        require(first.expired(), "a replaced device stays open");
        for (const char *choice : {"a", "b", "c"}) {
            chooseGpu(choice);
            setGpuAnalysis(true);
        }
        std::cout << "OK\n";
    } catch (const std::exception &error) {
        std::cerr << "GPU switch check: " << error.what() << "\n";
        result = 1;
    }
    stopGpu();
    return result;
}
