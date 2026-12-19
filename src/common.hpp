#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>

namespace videostab {

enum class Mode {
    Still,
    Padding,
    PaddingX,
    PaddingY,
};

enum class Engine {
    OpenCv,
    FilmCraft,
    Ffmpeg,
};

enum class OpenCvMethod {
    Similarity,
    Homography,
    PhaseSimilarity,
    Phase,
};

struct StabilizeParams {
    std::string input;
    std::string output;
    std::string mask;
    Mode mode = Mode::Padding;
    Engine engine = Engine::OpenCv;
    OpenCvMethod method = OpenCvMethod::Phase;
};

using ProgressCallback =
    std::function<void(const char*, std::size_t, std::size_t)>;

class StabilizationCancelled : public std::runtime_error {
public:
    StabilizationCancelled() : std::runtime_error("stabilization cancelled") {}
};

const char* modeName(Mode mode);
const char* engineName(Engine engine);
const char* methodName(OpenCvMethod method);
std::string lowercase(std::string value);
std::string stabilize(const StabilizeParams& params,
                      const ProgressCallback& progress = {},
                      const std::atomic_bool* cancel = nullptr);

}  // namespace videostab
