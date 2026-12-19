#include "../src/common.cpp"

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

cv::Point2d project(const cv::Matx33d& matrix, cv::Point2d point) {
    const cv::Vec3d mapped = matrix * cv::Vec3d(point.x, point.y, 1.0);
    return {mapped[0] / mapped[2], mapped[1] / mapped[2]};
}

void checkMotion(const cv::Mat& original, const cv::Matx33d& expected,
                 OpenCvMethod method, double tolerance) {
    cv::Mat moved;
    cv::warpPerspective(original, moved, cv::Mat(expected), original.size());
    const cv::Matx33d actual = estimateMotion(original, moved, {}, 1, method);
    for (const cv::Point2d point : {cv::Point2d(100, 80),
                                    cv::Point2d(400, 80),
                                    cv::Point2d(400, 300),
                                    cv::Point2d(100, 300)}) {
        require(cv::norm(project(actual, point) - project(expected, point)) <
                    tolerance,
                "motion estimate does not reproduce the synthetic transform");
    }
}

}  // namespace

int main() {
    try {
        cv::Mat image(384, 512, CV_8UC1);
        cv::RNG rng(12345);
        rng.fill(image, cv::RNG::UNIFORM, 0, 256);
        cv::GaussianBlur(image, image, cv::Size(3, 3), 0.6);

        const cv::Matx33d translation(1, 0, 32, 0, 1, -18, 0, 0, 1);
        checkMotion(image, translation, OpenCvMethod::Phase, 1.0);
        checkMotion(image, translation, OpenCvMethod::PhaseSimilarity, 1.0);
        cv::Mat moved;
        cv::warpPerspective(image, moved, cv::Mat(translation), image.size());
        cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
        mask(cv::Rect(80, 60, 350, 260)).setTo(255);
        const cv::Point2d maskedShift = estimatePhaseShift(image, moved, mask, 1);
        require(cv::norm(maskedShift - cv::Point2d(32, -18)) < 1.0,
                "masked phase correlation did not recover translation");
        const cv::Matx33d similarity(1.002, -0.015, 4,
                                    0.015, 1.002, -3, 0, 0, 1);
        checkMotion(image, similarity, OpenCvMethod::Similarity, 1.0);
        const cv::Matx33d perspective(1.0, 0.008, 3, -0.004, 1.0, -2,
                                      0.00006, -0.00004, 1);
        checkMotion(image, perspective, OpenCvMethod::Homography, 1.5);

        const double crop = requiredCropScale({perspective}, image.size());
        require(outputCornersMapInside(perspective, crop, image.size()),
                "projective crop leaves output corners outside the source");
        require(!outputCornersMapInside(perspective, 1.0, image.size()),
                "projective crop failed to detect exposed borders");
        bool rejected = false;
        try {
            validateHomography(cv::Matx33d(1, 0, 0, 0, 1, 0,
                                          -0.01, 0, 1), image.size(), 1);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "homography crossing the projective horizon accepted");
        rejected = false;
        try {
            cv::Mat blank = cv::Mat::zeros(image.size(), image.type());
            estimateMotion(blank, blank, {}, 1, OpenCvMethod::Phase);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "featureless phase correlation accepted");
        rejected = false;
        try {
            const cv::Matx33d largeTranslation(1, 0, 140, 0, 1, 0, 0, 0, 1);
            cv::warpPerspective(image, moved, cv::Mat(largeTranslation),
                                image.size());
            estimateMotion(image, moved, {}, 1, OpenCvMethod::Phase);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "excessive phase shift accepted");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
