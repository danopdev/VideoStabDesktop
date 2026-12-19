#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video.hpp>
#include <opencv2/videoio.hpp>
#include "common.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fcntl.h>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using videostab::Engine;
using videostab::Mode;
using videostab::OpenCvMethod;
using videostab::ProgressCallback;
using videostab::StabilizationCancelled;
using videostab::engineName;
using videostab::lowercase;
using videostab::modeName;

void throwIfCancelled(const std::atomic_bool* cancel) {
    if (cancel != nullptr && cancel->load()) {
        throw StabilizationCancelled();
    }
}

struct Pose {
    double x = 0.0;
    double y = 0.0;
    double angle = 0.0;
    double scale = 1.0;
};

struct Options {
    std::string input;
    std::string output;
    std::string mask;
    std::filesystem::path outputBase;
    std::size_t outputSuffix = 0;
    bool outputSpecified = false;
    Mode mode = Mode::Padding;
    Engine engine = Engine::OpenCv;
    OpenCvMethod method = OpenCvMethod::Phase;
};

struct Analysis {
    std::vector<cv::Matx33d> cameraPath;
    double fps = 0.0;
    cv::Size frameSize;
};

std::filesystem::path outputCandidate(const Options& options,
                                      std::size_t suffix) {
    const std::filesystem::path base(options.outputBase);
    std::string filename = base.stem().string();
    if (suffix > 0) {
        std::ostringstream padded;
        padded << '-' << std::setw(3) << std::setfill('0') << suffix;
        filename += padded.str();
    }
    filename += base.extension().string();
    return base.parent_path() / filename;
}

void chooseAvailableOutput(Options& options) {
    for (;;) {
        const std::filesystem::path candidate =
            outputCandidate(options, options.outputSuffix);
        std::error_code error;
        const bool exists = std::filesystem::exists(candidate, error);
        if (error) {
            throw std::runtime_error("could not inspect output path '" +
                                     candidate.string() + "': " +
                                     error.message());
        }
        if (!exists) {
            options.output = candidate.string();
            return;
        }
        ++options.outputSuffix;
    }
}

cv::Matx33d affine3x3(const cv::Mat& affine) {
    return cv::Matx33d(affine.at<double>(0, 0), affine.at<double>(0, 1),
                       affine.at<double>(0, 2), affine.at<double>(1, 0),
                       affine.at<double>(1, 1), affine.at<double>(1, 2), 0.0,
                       0.0, 1.0);
}

Pose decomposePose(const cv::Matx33d& transform, cv::Point2d center) {
    const double scale =
        std::hypot(transform(0, 0), transform(1, 0));
    if (!std::isfinite(scale) || scale <= 1e-9) {
        throw std::runtime_error("estimated motion has an invalid scale");
    }
    const double angle = std::atan2(transform(1, 0), transform(0, 0));
    const double denominator =
        transform(2, 0) * center.x + transform(2, 1) * center.y +
        transform(2, 2);
    if (!std::isfinite(denominator) || std::abs(denominator) < 1e-9) {
        throw std::runtime_error("estimated camera path has an invalid perspective");
    }
    const double mappedCenterX = (
        transform(0, 0) * center.x + transform(0, 1) * center.y +
        transform(0, 2)) / denominator;
    const double mappedCenterY = (
        transform(1, 0) * center.x + transform(1, 1) * center.y +
        transform(1, 2)) / denominator;
    return Pose{mappedCenterX - center.x, mappedCenterY - center.y, angle,
                scale};
}

cv::Matx33d poseTransform(const Pose& pose, cv::Point2d center) {
    const double cosine = pose.scale * std::cos(pose.angle);
    const double sine = pose.scale * std::sin(pose.angle);
    return cv::Matx33d(
        cosine, -sine,
        center.x + pose.x - cosine * center.x + sine * center.y, sine,
        cosine, center.y + pose.y - sine * center.x - cosine * center.y, 0.0,
        0.0, 1.0);
}

cv::Point2d estimatePhaseShift(const cv::Mat& previous, const cv::Mat& current,
                               const cv::Mat& mask, std::size_t frameIndex) {
    cv::Mat before;
    cv::Mat after;
    previous.convertTo(before, CV_32F);
    current.convertTo(after, CV_32F);
    before -= cv::mean(before, mask)[0];
    after -= cv::mean(after, mask)[0];
    if (!mask.empty()) {
        before.setTo(0, mask == 0);
        after.setTo(0, mask == 0);
    }
    cv::Mat window;
    cv::createHanningWindow(window, previous.size(), CV_32F);
    double response = 0.0;
    const cv::Point2d shift = cv::phaseCorrelate(before, after, window, &response);
    if (!std::isfinite(shift.x) || !std::isfinite(shift.y) ||
        !std::isfinite(response) || response < 0.1 ||
        std::abs(shift.x) > previous.cols / 4.0 ||
        std::abs(shift.y) > previous.rows / 4.0) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": unreliable phase correlation or shift exceeds 25% of frame size");
    }
    return shift;
}

void validateHomography(const cv::Matx33d& transform, cv::Size size,
                        std::size_t frameIndex, bool cumulative = false) {
    const cv::Point2d corners[] = {{0, 0}, {double(size.width - 1), 0},
        {double(size.width - 1), double(size.height - 1)},
        {0, double(size.height - 1)}};
    std::vector<cv::Point2f> mapped;
    double denominatorSign = 0.0;
    for (const cv::Point2d& corner : corners) {
        const cv::Vec3d point = transform * cv::Vec3d(corner.x, corner.y, 1.0);
        if (!std::isfinite(point[0]) || !std::isfinite(point[1]) ||
            !std::isfinite(point[2]) || std::abs(point[2]) < 1e-6 ||
            (denominatorSign != 0.0 && point[2] * denominatorSign <= 0.0)) {
            throw std::runtime_error("frame " + std::to_string(frameIndex) +
                                     ": invalid homography perspective");
        }
        denominatorSign = point[2];
        const cv::Point2d result(point[0] / point[2], point[1] / point[2]);
        if (!cumulative &&
            cv::norm(result - corner) > std::hypot(size.width, size.height)) {
            throw std::runtime_error("frame " + std::to_string(frameIndex) +
                                     ": implausible homography displacement");
        }
        mapped.emplace_back(static_cast<float>(result.x),
                            static_cast<float>(result.y));
    }
    const double area = cv::contourArea(mapped, true);
    const double originalArea = double(size.width - 1) * (size.height - 1);
    if (!cv::isContourConvex(mapped) || !std::isfinite(area) ||
        area < originalArea * (cumulative ? 1e-6 : 0.25) ||
        (!cumulative && area > originalArea * 4.0)) {
        throw std::runtime_error("frame " + std::to_string(frameIndex) +
                                 ": implausible homography shape or scale");
    }
}

cv::Matx33d estimateMotion(const cv::Mat& previous, const cv::Mat& current,
                           const cv::Mat& mask, std::size_t frameIndex,
                           OpenCvMethod method) {
    if (method == OpenCvMethod::Phase) {
        const cv::Point2d shift =
            estimatePhaseShift(previous, current, mask, frameIndex);
        return cv::Matx33d(1, 0, shift.x, 0, 1, shift.y, 0, 0, 1);
    }
    std::vector<cv::Point2f> previousPoints;
    cv::goodFeaturesToTrack(previous, previousPoints, 400, 0.01, 10.0,
                            mask.empty() ? cv::noArray() : cv::InputArray(mask),
                            5, false, 0.04);
    if (previousPoints.size() < 12) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": too few image features; motion cannot be estimated reliably");
    }
    cv::cornerSubPix(
        previous, previousPoints, cv::Size(5, 5), cv::Size(-1, -1),
        cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20,
                         0.01));

    std::vector<cv::Point2f> currentPoints;
    std::vector<unsigned char> forwardStatus;
    std::vector<float> forwardErrors;
    const cv::Size flowWindow(25, 25);
    const cv::TermCriteria flowCriteria(
        cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.01);
    int flowFlags = 0;
    if (method == OpenCvMethod::PhaseSimilarity) {
        const cv::Point2d shift =
            estimatePhaseShift(previous, current, mask, frameIndex);
        currentPoints.reserve(previousPoints.size());
        for (const cv::Point2f& point : previousPoints) {
            currentPoints.emplace_back(point.x + static_cast<float>(shift.x),
                                       point.y + static_cast<float>(shift.y));
        }
        flowFlags = cv::OPTFLOW_USE_INITIAL_FLOW;
    }
    cv::calcOpticalFlowPyrLK(previous, current, previousPoints, currentPoints,
                             forwardStatus, forwardErrors, flowWindow, 3,
                             flowCriteria, flowFlags, 1e-4);

    std::vector<cv::Point2f> returnedPoints;
    std::vector<unsigned char> backwardStatus;
    std::vector<float> backwardErrors;
    if (flowFlags != 0) {
        returnedPoints = previousPoints;
    }
    cv::calcOpticalFlowPyrLK(current, previous, currentPoints, returnedPoints,
                             backwardStatus, backwardErrors, flowWindow, 3,
                             flowCriteria, flowFlags, 1e-4);

    std::vector<cv::Point2f> trackedPrevious;
    std::vector<cv::Point2f> trackedCurrent;
    for (std::size_t index = 0; index < forwardStatus.size(); ++index) {
        if (!forwardStatus[index] || !backwardStatus[index]) {
            continue;
        }
        const cv::Point2f roundTripError =
            previousPoints[index] - returnedPoints[index];
        if (std::hypot(roundTripError.x, roundTripError.y) > 1.5) {
            continue;
        }
        if (currentPoints[index].x < 1.0f || currentPoints[index].y < 1.0f ||
            currentPoints[index].x >= current.cols - 1.0f ||
            currentPoints[index].y >= current.rows - 1.0f) {
            continue;
        }
        if (!mask.empty() &&
            mask.at<unsigned char>(cvRound(currentPoints[index].y),
                                   cvRound(currentPoints[index].x)) == 0) {
            continue;
        }
        trackedPrevious.push_back(previousPoints[index]);
        trackedCurrent.push_back(currentPoints[index]);
    }
    if (trackedPrevious.size() < 12) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": too few consistent optical-flow tracks; this may be a scene "
            "cut or very blurred frame");
    }

    cv::Mat inliers;
    const cv::Mat estimated =
        method == OpenCvMethod::Homography
            ? cv::findHomography(trackedPrevious, trackedCurrent, cv::RANSAC,
                                 2.5, inliers, 2000, 0.99)
            : cv::estimateAffinePartial2D(trackedPrevious, trackedCurrent,
                                          inliers, cv::RANSAC, 2.5, 2000,
                                          0.99, 5);
    if (estimated.empty()) {
        throw std::runtime_error("frame " + std::to_string(frameIndex) +
                                 ": OpenCV could not estimate frame motion");
    }

    int inlierCount = 0;
    for (int index = 0; index < inliers.rows; ++index) {
        if (inliers.at<unsigned char>(index, 0) != 0) {
            ++inlierCount;
        }
    }
    const double inlierRatio =
        static_cast<double>(inlierCount) / trackedPrevious.size();
    if (inlierCount < 10 || inlierRatio < 0.35) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": motion estimate rejected (only " +
            std::to_string(inlierCount) + " RANSAC inliers)");
    }

    const cv::Matx33d transform = method == OpenCvMethod::Homography
                                      ? cv::Matx33d(estimated)
                                      : affine3x3(estimated);
    if (method == OpenCvMethod::Homography) {
        validateHomography(transform, previous.size(), frameIndex);
        return transform;
    }
    const Pose pose = decomposePose(
        transform, cv::Point2d(previous.cols / 2.0, previous.rows / 2.0));
    const double maxTranslation =
        0.5 * std::hypot(previous.cols, previous.rows);
    if (!std::isfinite(pose.x) || !std::isfinite(pose.y) ||
        !std::isfinite(pose.angle) || pose.scale < 0.5 || pose.scale > 2.0 ||
        std::hypot(pose.x, pose.y) > maxTranslation) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": implausible motion estimate; stopping to avoid corrupting "
            "the stabilized result");
    }
    return transform;
}

cv::Matx33d estimateFilmCraftMotion(const cv::Mat& previous,
                                    const cv::Mat& current,
                                    const cv::Mat& mask,
                                    std::size_t frameIndex) {
    constexpr int analysisWidth = 160;
    constexpr int searchRadius = 12;
    const int factor = std::max(1, previous.cols / analysisWidth);
    const cv::Size smallSize(previous.cols / factor, previous.rows / factor);
    if (smallSize.width <= 2 * searchRadius + 2 ||
        smallSize.height <= 2 * searchRadius + 2) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": frame is too small for FilmCraft motion search");
    }

    cv::Mat smallPrevious;
    cv::Mat smallCurrent;
    cv::Mat smallMask;
    cv::resize(previous, smallPrevious, smallSize, 0.0, 0.0, cv::INTER_AREA);
    cv::resize(current, smallCurrent, smallSize, 0.0, 0.0, cv::INTER_AREA);
    if (!mask.empty()) {
        cv::resize(mask, smallMask, smallSize, 0.0, 0.0, cv::INTER_NEAREST);
    }
    cv::Scalar mean;
    cv::Scalar deviation;
    cv::meanStdDev(smallPrevious, mean, deviation);
    if (deviation[0] < 4.0) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": too little image detail for FilmCraft motion search");
    }

    auto cost = [&](int dx, int dy) {
        std::uint64_t total = 0;
        std::uint64_t samples = 0;
        for (int y = searchRadius; y < smallSize.height - searchRadius;
             y += 2) {
            const auto* currentRow = smallCurrent.ptr<unsigned char>(y);
            const auto* previousRow =
                smallPrevious.ptr<unsigned char>(y - dy);
            const auto* currentMaskRow =
                smallMask.empty() ? nullptr : smallMask.ptr<unsigned char>(y);
            const auto* previousMaskRow =
                smallMask.empty()
                    ? nullptr
                    : smallMask.ptr<unsigned char>(y - dy);
            for (int x = searchRadius; x < smallSize.width - searchRadius;
                 x += 2) {
                if (currentMaskRow != nullptr &&
                    (currentMaskRow[x] == 0 ||
                     previousMaskRow[x - dx] == 0)) {
                    continue;
                }
                const unsigned char before = previousRow[x - dx];
                total += static_cast<std::uint64_t>(
                    std::abs(static_cast<int>(currentRow[x]) -
                             static_cast<int>(before)));
                ++samples;
            }
        }
        return samples < 32
                   ? std::numeric_limits<double>::infinity()
                   : static_cast<double>(total) / samples;
    };

    int bestX = 0;
    int bestY = 0;
    double bestCost = std::numeric_limits<double>::infinity();
    for (int dy = -searchRadius; dy <= searchRadius; ++dy) {
        for (int dx = -searchRadius; dx <= searchRadius; ++dx) {
            const double candidateCost = cost(dx, dy);
            if (candidateCost < bestCost) {
                bestCost = candidateCost;
                bestX = dx;
                bestY = dy;
            }
        }
    }
    if (!std::isfinite(bestCost)) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": mask leaves too few valid pixels for FilmCraft motion search");
    }
    if (std::abs(bestX) == searchRadius ||
        std::abs(bestY) == searchRadius) {
        throw std::runtime_error(
            "frame " + std::to_string(frameIndex) +
            ": FilmCraft motion exceeded its search range; reduce "
            "inter-frame movement or use the OpenCV engine");
    }

    auto refine = [&](double minus, double plus) {
        const double m = minus;
        const double p = plus;
        const double center = bestCost;
        const double curvature = m + p - 2.0 * center;
        if (curvature <= 0.0) {
            return 0.0;
        }
        return std::clamp((m - p) / (2.0 * curvature), -0.5, 0.5);
    };
    const double subpixelX =
        refine(cost(bestX - 1, bestY), cost(bestX + 1, bestY));
    const double subpixelY =
        refine(cost(bestX, bestY - 1), cost(bestX, bestY + 1));
    const double dx = (bestX + subpixelX) * factor;
    const double dy = (bestY + subpixelY) * factor;
    return cv::Matx33d(1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0);
}

cv::Mat loadMotionMask(const std::string& maskPath, cv::Size frameSize) {
    if (maskPath.empty()) {
        return {};
    }
    cv::Mat mask = cv::imread(maskPath, cv::IMREAD_GRAYSCALE);
    if (mask.empty()) {
        throw std::runtime_error("could not load mask image '" + maskPath +
                                 "'");
    }
    if (mask.size() != frameSize) {
        throw std::runtime_error(
            "mask dimensions must match video frame dimensions (" +
            std::to_string(frameSize.width) + "x" +
            std::to_string(frameSize.height) + ")");
    }
    cv::threshold(mask, mask, 0, 255, cv::THRESH_BINARY);
    if (cv::countNonZero(mask) == 0) {
        throw std::runtime_error(
            "mask contains no nonzero pixels; use white/nonzero pixels for "
            "the region to analyze");
    }
    return mask;
}

Analysis analyze(const std::string& input, Engine engine, OpenCvMethod method,
                 const std::string& maskPath,
                 const ProgressCallback& progress,
                 const std::atomic_bool* cancel) {
    cv::VideoCapture capture(input);
    if (!capture.isOpened()) {
        throw std::runtime_error("could not open input video '" + input + "'");
    }

    Analysis analysis;
    analysis.fps = capture.get(cv::CAP_PROP_FPS);
    const double reportedFrameCount = capture.get(cv::CAP_PROP_FRAME_COUNT);
    const std::size_t totalFrames =
        std::isfinite(reportedFrameCount) && reportedFrameCount > 0.0
            ? static_cast<std::size_t>(reportedFrameCount)
            : 0;
    cv::Mat previousColor;
    if (!capture.read(previousColor) || previousColor.empty()) {
        throw std::runtime_error("input video has no frames");
    }
    analysis.frameSize = previousColor.size();
    const cv::Mat motionMask = loadMotionMask(maskPath, analysis.frameSize);

    cv::Mat previousGray;
    cv::cvtColor(previousColor, previousGray, cv::COLOR_BGR2GRAY);
    analysis.cameraPath.emplace_back(cv::Matx33d::eye());
    std::size_t frameIndex = 1;
    progress("Analyze", frameIndex, totalFrames);
    for (;;) {
        throwIfCancelled(cancel);
        cv::Mat currentColor;
        if (!capture.read(currentColor) || currentColor.empty()) {
            break;
        }
        if (currentColor.size() != analysis.frameSize) {
            throw std::runtime_error(
                "frame " + std::to_string(frameIndex) +
                ": frame dimensions changed within the input video");
        }
        cv::Mat currentGray;
        cv::cvtColor(currentColor, currentGray, cv::COLOR_BGR2GRAY);
        const cv::Matx33d step =
            engine == Engine::OpenCv
                ? estimateMotion(previousGray, currentGray, motionMask,
                                 frameIndex, method)
                : estimateFilmCraftMotion(previousGray, currentGray,
                                          motionMask, frameIndex);
        throwIfCancelled(cancel);
        cv::Matx33d path = step * analysis.cameraPath.back();
        if (engine == Engine::OpenCv && method == OpenCvMethod::Homography) {
            if (!std::isfinite(path(2, 2)) || std::abs(path(2, 2)) < 1e-9) {
                throw std::runtime_error(
                    "frame " + std::to_string(frameIndex) +
                    ": accumulated homography is invalid");
            }
            path *= 1.0 / path(2, 2);
            validateHomography(path, analysis.frameSize, frameIndex, true);
        }
        analysis.cameraPath.push_back(path);
        previousGray = std::move(currentGray);
        ++frameIndex;
        progress("Analyze", frameIndex, totalFrames);
    }
    return analysis;
}

std::vector<cv::Matx33d> stabilizationTransforms(const Analysis& analysis,
                                                  Mode mode) {
    const cv::Point2d center(analysis.frameSize.width / 2.0,
                             analysis.frameSize.height / 2.0);
    std::vector<Pose> cameraPoses;
    cameraPoses.reserve(analysis.cameraPath.size());
    for (const cv::Matx33d& camera : analysis.cameraPath) {
        cameraPoses.push_back(decomposePose(camera, center));
    }

    const std::size_t count = cameraPoses.size();
    const bool distributeX =
        mode == Mode::Padding || mode == Mode::PaddingX;
    const bool distributeY =
        mode == Mode::Padding || mode == Mode::PaddingY;
    const double stepX =
        count == 0 ? 0.0 : cameraPoses.back().x / static_cast<double>(count);
    const double stepY =
        count == 0 ? 0.0 : cameraPoses.back().y / static_cast<double>(count);

    std::vector<cv::Matx33d> corrections;
    corrections.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        Pose target;
        if (mode != Mode::Still) {
            target.x = distributeX ? stepX * index : 0.0;
            target.y = distributeY ? stepY * index : 0.0;
        }
        const cv::Matx33d targetPath = poseTransform(target, center);
        corrections.push_back(targetPath * analysis.cameraPath[index].inv());
    }
    if (!corrections.empty()) {
        corrections.front() = cv::Matx33d::eye();
    }
    return corrections;
}

bool outputCornersMapInside(const cv::Matx33d& correction, double zoom,
                            cv::Size size) {
    const cv::Point2d center(size.width / 2.0, size.height / 2.0);
    const cv::Matx33d zoomTransform(
        zoom, 0.0, center.x * (1.0 - zoom), 0.0, zoom,
        center.y * (1.0 - zoom), 0.0, 0.0, 1.0);
    const cv::Matx33d inverse = (zoomTransform * correction).inv();
    const double right = static_cast<double>(size.width - 1);
    const double bottom = static_cast<double>(size.height - 1);
    const cv::Point2d outputCorners[] = {
        {0.0, 0.0}, {right, 0.0}, {right, bottom}, {0.0, bottom}};
    constexpr double epsilon = 1e-5;
    double denominatorSign = 0.0;
    for (const cv::Point2d& corner : outputCorners) {
        const cv::Vec3d source = inverse * cv::Vec3d(corner.x, corner.y, 1.0);
        if (!std::isfinite(source[0]) || !std::isfinite(source[1]) ||
            !std::isfinite(source[2]) || std::abs(source[2]) < 1e-9 ||
            (denominatorSign != 0.0 && source[2] * denominatorSign <= 0.0)) {
            return false;
        }
        denominatorSign = source[2];
        const double x = source[0] / source[2];
        const double y = source[1] / source[2];
        if (x < -epsilon || y < -epsilon ||
            x > right + epsilon || y > bottom + epsilon) {
            return false;
        }
    }
    return true;
}

double requiredCropScale(const std::vector<cv::Matx33d>& corrections,
                         cv::Size size) {
    double required = 1.0;
    for (const cv::Matx33d& correction : corrections) {
        if (outputCornersMapInside(correction, 1.0, size)) {
            continue;
        }
        double high = 1.05;
        while (high < 32.0 && !outputCornersMapInside(correction, high, size)) {
            high *= 1.5;
        }
        if (!outputCornersMapInside(correction, high, size)) {
            throw std::runtime_error(
                "camera correction moves the frame too far to cover the "
                "output, even with a 32x crop");
        }
        double low = 1.0;
        for (int iteration = 0; iteration < 40; ++iteration) {
            const double middle = (low + high) / 2.0;
            if (outputCornersMapInside(correction, middle, size)) {
                high = middle;
            } else {
                low = middle;
            }
        }
        required = std::max(required, high);
    }
    return required * 1.002;
}

class TemporaryFile {
public:
    explicit TemporaryFile(std::filesystem::path path)
        : path_(std::move(path)) {}
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    ~TemporaryFile() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

std::filesystem::path temporaryPath(const std::string& output,
                                    const std::string& suffix) {
    const std::filesystem::path outputPath(output);
    const std::string stem = outputPath.stem().string();
    return std::filesystem::temp_directory_path() /
           (stem + ".videostab-" + std::to_string(getpid()) + suffix);
}

std::filesystem::path partialOutputPath(const std::string& output,
                                        bool inTempDirectory = true) {
    const std::filesystem::path outputPath(output);
    return (inTempDirectory ? std::filesystem::temp_directory_path()
                            : outputPath.parent_path()) /
           (outputPath.stem().string() + ".videostab-" +
            std::to_string(getpid()) + ".partial" +
            outputPath.extension().string());
}

int runFfmpeg(const std::vector<std::string>& arguments,
              const std::atomic_bool* cancel,
              const ProgressCallback& progress = {},
              const char* stage = "FFmpeg",
              std::size_t total = 0) {
    int progressPipe[2];
    if (::pipe(progressPipe) != 0) {
        throw std::runtime_error("could not create FFmpeg progress pipe");
    }
    const pid_t child = fork();
    if (child < 0) {
        ::close(progressPipe[0]);
        ::close(progressPipe[1]);
        throw std::runtime_error("could not start FFmpeg process");
    }
    if (child == 0) {
        ::close(progressPipe[0]);
        if (::dup2(progressPipe[1], STDOUT_FILENO) < 0) {
            ::close(progressPipe[1]);
            _exit(127);
        }
        ::close(progressPipe[1]);
        std::vector<char*> argv;
        argv.reserve(arguments.size() + 1);
        for (const std::string& argument : arguments) {
            argv.push_back(const_cast<char*>(argument.c_str()));
        }
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        std::perror("ffmpeg");
        _exit(127);
    }

    ::close(progressPipe[1]);
    ::fcntl(progressPipe[0], F_SETFL,
            ::fcntl(progressPipe[0], F_GETFL, 0) | O_NONBLOCK);
    std::string progressText;
    progress(stage, 0, total);
    int status = 0;
    for (;;) {
        char buffer[4096];
        for (;;) {
            const ssize_t bytes = ::read(progressPipe[0], buffer, sizeof(buffer));
            if (bytes > 0) {
                progressText.append(buffer, static_cast<std::size_t>(bytes));
            } else {
                break;
            }
        }
        std::size_t lineStart = 0;
        for (;;) {
            const std::size_t lineEnd = progressText.find('\n', lineStart);
            if (lineEnd == std::string::npos) {
                if (lineStart > 0) {
                    progressText.erase(0, lineStart);
                }
                break;
            }
            const std::string line =
                progressText.substr(lineStart, lineEnd - lineStart);
            lineStart = lineEnd + 1;
            constexpr char framePrefix[] = "frame=";
            if (line.rfind(framePrefix, 0) == 0 && total > 0) {
                char* end = nullptr;
                const long long frame =
                    std::strtoll(line.c_str() + sizeof(framePrefix) - 1,
                                 &end, 10);
                if (end != line.c_str() + sizeof(framePrefix) - 1 &&
                    frame >= 0) {
                    progress(stage, std::min(total,
                                             static_cast<std::size_t>(frame)),
                             total);
                }
            }
        }

        const pid_t result = waitpid(child, &status, WNOHANG);
        if (result == child) {
            break;
        }
        if (result < 0 && errno != EINTR) {
            ::close(progressPipe[0]);
            throw std::runtime_error("could not wait for FFmpeg process");
        }
        if (cancel != nullptr && cancel->load()) {
            if (::kill(child, SIGTERM) < 0 && errno != ESRCH) {
                ::close(progressPipe[0]);
                throw std::runtime_error("could not stop FFmpeg process");
            }
            while (waitpid(child, &status, 0) < 0) {
                if (errno != EINTR) {
                    ::close(progressPipe[0]);
                    throw std::runtime_error(
                        "could not wait for stopped FFmpeg process");
                }
            }
            ::close(progressPipe[0]);
            throw StabilizationCancelled();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    ::close(progressPipe[0]);
    throwIfCancelled(cancel);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error(
            "FFmpeg failed; check that FFmpeg and the vidstab filters are "
            "installed and that the input audio is compatible with the "
            "selected output container");
    }
    if (total > 0) {
        progress(stage, total, total);
    }
    return status;
}

void writeVideoOnly(const std::string& input, const std::string& temporary,
                    double fps, cv::Size frameSize,
                    const std::vector<cv::Matx33d>& corrections,
                    double cropScale, bool perspective,
                    const ProgressCallback& progress,
                    const std::atomic_bool* cancel) {
    cv::VideoCapture capture(input);
    if (!capture.isOpened()) {
        throw std::runtime_error("could not reopen input video '" + input +
                                 "'");
    }
    cv::VideoWriter writer(
        temporary, cv::CAP_FFMPEG, cv::VideoWriter::fourcc('H', '2', '6', '4'),
        fps, frameSize);
    if (!writer.isOpened()) {
        throw std::runtime_error(
            "could not create H.264 temporary video; this OpenCV build may "
            "not have an H.264 encoder available through its FFmpeg backend");
    }

    const cv::Point2d center(frameSize.width / 2.0, frameSize.height / 2.0);
    const cv::Matx33d zoom(
        cropScale, 0.0, center.x * (1.0 - cropScale), 0.0, cropScale,
        center.y * (1.0 - cropScale), 0.0, 0.0, 1.0);
    for (std::size_t index = 0; index < corrections.size(); ++index) {
        throwIfCancelled(cancel);
        cv::Mat frame;
        if (!capture.read(frame) || frame.empty()) {
            throw std::runtime_error(
                "input video ended before all analyzed frames were written");
        }
        const cv::Matx33d transform = zoom * corrections[index];
        cv::Mat stabilized;
        if (perspective) {
            cv::warpPerspective(frame, stabilized, cv::Mat(transform), frameSize,
                                cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar());
        } else {
            const cv::Mat affine = (cv::Mat_<double>(2, 3)
                                        << transform(0, 0), transform(0, 1),
                transform(0, 2), transform(1, 0), transform(1, 1),
                transform(1, 2));
            cv::warpAffine(frame, stabilized, affine, frameSize, cv::INTER_CUBIC,
                           cv::BORDER_CONSTANT, cv::Scalar());
        }
        writer.write(stabilized);
        progress("Render", index + 1, corrections.size());
    }

    throwIfCancelled(cancel);
    cv::Mat extraFrame;
    if (capture.read(extraFrame) && !extraFrame.empty()) {
        throw std::runtime_error(
            "input video gained frames between analysis and rendering");
    }
    writer.release();
    capture.release();
}

void applyFfmpeg(Options& options, Mode mode,
                 const ProgressCallback& progress,
                 const std::atomic_bool* cancel) {
    throwIfCancelled(cancel);
    const std::filesystem::path inputPath =
        std::filesystem::absolute(options.input).lexically_normal();
    const std::filesystem::path outputPath =
        std::filesystem::absolute(options.output).lexically_normal();
    if (inputPath == outputPath) {
        throw std::invalid_argument("input and output paths must be different");
    }
    if (!options.mask.empty()) {
        throw std::invalid_argument(
            "the FFmpeg engine does not support stabilization masks");
    }

    cv::VideoCapture capture(options.input);
    if (!capture.isOpened()) {
        throw std::runtime_error("could not open input video '" +
                                 options.input + "'");
    }
    const double reportedFrameCount =
        capture.get(cv::CAP_PROP_FRAME_COUNT);
    std::size_t totalFrames =
        std::isfinite(reportedFrameCount) && reportedFrameCount > 0.0
            ? static_cast<std::size_t>(reportedFrameCount)
            : 0;
    capture.release();

    TemporaryFile transformData(temporaryPath(options.output, ".trf"));
    TemporaryFile partialOutput(partialOutputPath(options.output));
    std::remove(partialOutput.path().c_str());

    std::ostringstream detectFilter;
    detectFilter << "vidstabdetect=result=" << transformData.path().string()
                 << ":shakiness=5:accuracy=15:stepsize=6:mincontrast=0.25";
    std::vector<std::string> detectArguments{
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats",
        "-nostdin", "-progress", "pipe:1", "-y", "-i", options.input,
        "-vf", detectFilter.str(), "-an", "-f", "null", "-"};

    runFfmpeg(detectArguments, cancel, progress, "Detect", totalFrames);
    throwIfCancelled(cancel);

    int smoothing = 10;
    int zoom = 5;
    if (mode == Mode::Still) {
        smoothing = 30;
        zoom = 0;
    } else if (mode == Mode::PaddingX || mode == Mode::PaddingY) {
        smoothing = 20;
    }

    std::ostringstream transformFilter;
    transformFilter << "vidstabtransform=input=" << transformData.path().string()
                    << ":smoothing=" << smoothing
                    << ":optalgo=opt:crop=black:zoom=" << zoom
                    << ":interpol=bicubic";
    std::vector<std::string> transformArguments{
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats",
        "-nostdin", "-progress", "pipe:1", "-y", "-i", options.input, "-vf",
        transformFilter.str(), "-map", "0:v:0", "-map", "0:a?",
        "-map_metadata", "0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-shortest", partialOutput.path().string()};

    runFfmpeg(transformArguments, cancel, progress, "Transform", totalFrames);
    throwIfCancelled(cancel);

    for (;;) {
        throwIfCancelled(cancel);
        std::error_code error;
        std::filesystem::remove(options.output, error);
        error.clear();
        std::filesystem::copy_file(partialOutput.path(), options.output,
                                   std::filesystem::copy_options::overwrite_existing,
                                   error);
        if (!error) {
            progress("Export", 1, 1);
            return;
        }
        ++options.outputSuffix;
        chooseAvailableOutput(options);
    }
}

void apply(Options& options, const Analysis& analysis,
           const std::vector<cv::Matx33d>& corrections, double cropScale,
           const ProgressCallback& progress,
           const std::atomic_bool* cancel) {
    throwIfCancelled(cancel);
    const std::filesystem::path inputPath =
        std::filesystem::absolute(options.input).lexically_normal();
    const std::filesystem::path outputPath =
        std::filesystem::absolute(options.output).lexically_normal();
    if (inputPath == outputPath) {
        throw std::invalid_argument("input and output paths must be different");
    }

    if (cropScale > 1.4) {
        std::cerr << "warning: stabilization requires " << (cropScale - 1.0) * 100.0
                  << "% crop/zoom; image detail will be reduced\n";
    }

    TemporaryFile videoOnly(temporaryPath(options.output, ".opencv.mkv"));
    TemporaryFile partialOutput(partialOutputPath(options.output, false));
    writeVideoOnly(options.input, videoOnly.path().string(), analysis.fps,
                   analysis.frameSize, corrections, cropScale,
                   options.engine == Engine::OpenCv &&
                       options.method == OpenCvMethod::Homography,
                   progress, cancel);

    std::vector<std::string> ffmpegArguments{
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i",
        videoOnly.path().string(), "-i", options.input, "-map", "0:v:0",
        "-map", "1:a?", "-map_metadata", "1", "-c:v", "copy", "-c:a",
        "copy", "-shortest"};
    const std::string extension =
        lowercase(std::filesystem::path(options.output).extension().string());
    if (extension == ".mp4" || extension == ".mov" || extension == ".m4v") {
        ffmpegArguments.insert(ffmpegArguments.end(),
                               {"-movflags", "+faststart"});
    }
    ffmpegArguments.push_back(partialOutput.path().string());
    progress("Mux", 0, 1);
    runFfmpeg(ffmpegArguments, cancel, progress, "Mux", 1);

    for (;;) {
        throwIfCancelled(cancel);
        if (::link(partialOutput.path().c_str(), options.output.c_str()) == 0) {
            progress("Mux", 1, 1);
            return;
        }
        if (errno != EEXIST) {
            throw std::runtime_error("could not publish output '" +
                                     options.output + "': " +
                                     std::string(std::strerror(errno)));
        }
        ++options.outputSuffix;
        chooseAvailableOutput(options);
    }
}

}  // namespace

namespace videostab {

std::string stabilize(const StabilizeParams& params,
                      const ProgressCallback& progress,
                      const std::atomic_bool* cancel) {
    Options options;
    options.input = params.input;
    options.mask = params.mask;
    options.mode = params.mode;
    options.engine = params.engine;
    options.method = params.method;
    options.outputSpecified = !params.output.empty();
    if (options.input.empty()) {
        throw std::invalid_argument("input path cannot be empty");
    }
    if (options.outputSpecified) {
        const std::filesystem::path requestedOutput(params.output);
        options.outputBase = requestedOutput.parent_path() /
                             requestedOutput.stem();
        options.outputBase += requestedOutput.extension().string();
    } else {
        const std::filesystem::path inputPath(options.input);
        options.outputBase =
            inputPath.parent_path() /
            (inputPath.stem().string() + "-" +
             lowercase(modeName(options.mode)));
        options.outputBase += inputPath.extension().string();
    }
    chooseAvailableOutput(options);
    throwIfCancelled(cancel);
    const ProgressCallback noProgress = [](const char*, std::size_t, std::size_t) {};
    const ProgressCallback& callback = progress ? progress : noProgress;
    if (options.engine == Engine::Ffmpeg) {
        applyFfmpeg(options, options.mode, callback, cancel);
        return options.output;
    }
    const Analysis analysis =
        analyze(options.input, options.engine, options.method, options.mask,
                callback, cancel);
    throwIfCancelled(cancel);
    if (!std::isfinite(analysis.fps) || analysis.fps <= 0.0) {
        throw std::runtime_error("input video has invalid FPS");
    }
    const std::vector<cv::Matx33d> corrections =
        stabilizationTransforms(analysis, options.mode);
    const double cropScale = requiredCropScale(corrections, analysis.frameSize);
    apply(options, analysis, corrections, cropScale, callback, cancel);
    return options.output;
}

}  // namespace videostab

namespace videostab {

const char* modeName(Mode mode) {
    switch (mode) {
        case Mode::Still:
            return "Still";
        case Mode::Padding:
            return "Padding";
        case Mode::PaddingX:
            return "PaddingX";
        case Mode::PaddingY:
            return "PaddingY";
    }
    return "Unknown";
}

const char* engineName(Engine engine) {
    switch (engine) {
        case Engine::OpenCv:
            return "OpenCV";
        case Engine::FilmCraft:
            return "FilmCraft";
        case Engine::Ffmpeg:
            return "FFmpeg";
    }
    return "Unknown";
}

const char* methodName(OpenCvMethod method) {
    switch (method) {
        case OpenCvMethod::Similarity:
            return "Similarity + RANSAC";
        case OpenCvMethod::Homography:
            return "Homography + RANSAC";
        case OpenCvMethod::PhaseSimilarity:
            return "Phase correlation + similarity";
        case OpenCvMethod::Phase:
            return "Phase correlation";
    }
    return "Unknown";
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return value;
}

}  // namespace videostab
