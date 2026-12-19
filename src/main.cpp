#include "common.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

const char* usage =
    "Usage: videostab <input> [-o <output>] "
    "[-mode Still|Padding|PaddingX|PaddingY] "
    "[-engine OpenCV|FilmCraft|FFmpeg] "
    "[-method similarity|homography|phase-similarity|phase] [-mask <image>]\n"
    "Default output: <input-name>-<mode><input-extension>, Padding; "
    "default OpenCV method: phase";

class TextProgress {
public:
    TextProgress() : enabled_(::isatty(STDERR_FILENO) != 0) {}

    ~TextProgress() {
        if (enabled_ && lineOpen_) {
            std::cerr << '\n';
        }
    }

    void update(const char* stage, std::size_t current, std::size_t total) {
        if (!enabled_ || total == 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const bool complete = current >= total;
        if (!complete && now - lastUpdate_ < std::chrono::milliseconds(100)) {
            return;
        }
        lastUpdate_ = now;
        const std::size_t bounded = std::min(current, total);
        const int percent = static_cast<int>(
            (100ULL * bounded) / static_cast<unsigned long long>(total));
        constexpr int barWidth = 30;
        const int filled = barWidth * percent / 100;
        std::cerr << '\r' << stage << " [";
        for (int index = 0; index < barWidth; ++index) {
            std::cerr << (index < filled ? '=' : ' ');
        }
        std::cerr << "] " << std::setw(3) << percent << "% (" << bounded << '/'
                  << total << ')' << std::flush;
        lineOpen_ = true;
        if (complete) {
            std::cerr << '\n';
            lineOpen_ = false;
        }
    }

private:
    bool enabled_;
    bool lineOpen_ = false;
    std::chrono::steady_clock::time_point lastUpdate_{};
};

videostab::Mode parseMode(const std::string& value) {
    const std::string normalized = videostab::lowercase(value);
    if (normalized == "still") {
        return videostab::Mode::Still;
    }
    if (normalized == "padding") {
        return videostab::Mode::Padding;
    }
    if (normalized == "paddingx") {
        return videostab::Mode::PaddingX;
    }
    if (normalized == "paddingy") {
        return videostab::Mode::PaddingY;
    }
    throw std::invalid_argument(
        "unknown mode '" + value +
        "'; expected Still, Padding, PaddingX, or PaddingY");
}

videostab::Engine parseEngine(const std::string& value) {
    const std::string normalized = videostab::lowercase(value);
    if (normalized == "opencv") {
        return videostab::Engine::OpenCv;
    }
    if (normalized == "filmcraft") {
        return videostab::Engine::FilmCraft;
    }
    if (normalized == "ffmpeg") {
        return videostab::Engine::Ffmpeg;
    }
    throw std::invalid_argument(
        "unknown engine '" + value +
        "'; expected OpenCV, FilmCraft, or FFmpeg");
}

videostab::OpenCvMethod parseMethod(const std::string& value) {
    const std::string normalized = videostab::lowercase(value);
    if (normalized == "similarity") return videostab::OpenCvMethod::Similarity;
    if (normalized == "homography") return videostab::OpenCvMethod::Homography;
    if (normalized == "phase-similarity") return videostab::OpenCvMethod::PhaseSimilarity;
    if (normalized == "phase") return videostab::OpenCvMethod::Phase;
    throw std::invalid_argument(
        "unknown OpenCV method '" + value +
        "'; expected similarity, homography, phase-similarity, or phase");
}

videostab::StabilizeParams parseArguments(int argc, char** argv) {
    if (argc < 2) {
        throw std::invalid_argument(usage);
    }
    if (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        std::cout << usage << '\n';
        std::exit(0);
    }

    videostab::StabilizeParams params;
    bool methodSpecified = false;
    params.input = argv[1];
    for (int index = 2; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "-h" || argument == "--help") {
            std::cout << usage << '\n';
            std::exit(0);
        }
        if (argument == "-o" || argument == "--output") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            params.output = argv[index];
            if (params.output.empty()) {
                throw std::invalid_argument("output path cannot be empty");
            }
        } else if (argument == "-mode" || argument == "--mode") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            params.mode = parseMode(argv[index]);
        } else if (argument == "-engine" || argument == "--engine") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            params.engine = parseEngine(argv[index]);
        } else if (argument == "-mask" || argument == "--mask") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            params.mask = argv[index];
            if (params.mask.empty()) {
                throw std::invalid_argument("mask path cannot be empty");
            }
        } else if (argument == "-method" || argument == "--method") {
            if (++index >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            params.method = parseMethod(argv[index]);
            methodSpecified = true;
        } else {
            throw std::invalid_argument("unexpected argument '" + argument +
                                        "'\n" + usage);
        }
    }
    if (methodSpecified && params.engine != videostab::Engine::OpenCv) {
        throw std::invalid_argument("-method is only available with the OpenCV engine");
    }
    return params;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        TextProgress progress;
        const videostab::StabilizeParams params = parseArguments(argc, argv);
        std::cerr << "Analyze motion in '" << params.input << "'\n";
        std::cerr << "Motion engine: " << videostab::engineName(params.engine)
                  << '\n';
        if (params.engine == videostab::Engine::OpenCv) {
            std::cerr << "OpenCV method: " << videostab::methodName(params.method)
                      << '\n';
        }
        const std::string output = videostab::stabilize(
            params, [&progress](const char* stage, std::size_t current,
                                std::size_t total) {
                progress.update(stage, current, total);
            });
        std::cerr << "Stabilize mode: " << videostab::modeName(params.mode)
                  << '\n';
        std::cerr << "Wrote '" << output << "'\n";
        std::cout << "OUTPUT_FILE=" << output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
