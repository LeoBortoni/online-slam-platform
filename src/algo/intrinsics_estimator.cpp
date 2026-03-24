#include "intrinsics_estimator.h"

#include <algorithm>
#include <expected>

#include <opencv2/opencv.hpp>

#include "core.h"

namespace algo
{
    std::expected<Intrinsics, IIntrinsicsEstimator::Error> DefaultIntrinsics::GetIntrinsics()
    {
        cv::VideoCapture cap(video_filepath_);

        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video." << std::endl;
            return std::unexpected(IIntrinsicsEstimator::Error::kNotOpenFile);
        }

        size_t width = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        size_t height = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

        double f = std::max(width, height) * 1.2;
        Eigen::Matrix3d K;
        K << f, 0, width / 2.0, 0, f, height / 2.0, 0, 0, 1;

        return Intrinsics{.K = K, .width = width, .height = height};
    }

    std::expected<Intrinsics, IIntrinsicsEstimator::Error> IntrinsicsEstimator::GetIntrinsics()
    {
        cv::VideoCapture cap(video_filepath_);

        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video." << std::endl;
            return std::unexpected(IIntrinsicsEstimator::Error::kNotOpenFile);
        }

        size_t width = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        size_t height = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

        Eigen::Matrix3d K;
        K << fx_, 0, cx_, 0, fy_, cy_, 0, 0, 1;

        return Intrinsics{.K = K, .width = width, .height = height};
    }
}