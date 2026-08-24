#include "algo/intrinsics_estimator.h"

#include <algorithm>
#include <fstream>
#include <expected>

#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>

#include "algo/core.h"

namespace algo
{
    std::expected<Intrinsics, DefaultIntrinsics::Error> DefaultIntrinsics::GetIntrinsics()
    {
        cv::VideoCapture cap(video_filepath_);

        if (!cap.isOpened())
        {
            LOG(ERROR) << "Error: Could not open video.";
            return std::unexpected(DefaultIntrinsics::Error::kNotOpenFile);
        }

        size_t width = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        size_t height = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

        double f = std::max(width, height) * 1.2;
        Eigen::Matrix3d K;
        K << f, 0, width / 2.0, 0, f, height / 2.0, 0, 0, 1;

        return Intrinsics{.K = K, .width = width, .height = height};
    }

    std::expected<Intrinsics, IntrinsicsEstimator::Error> IntrinsicsEstimator::GetIntrinsics()
    {
        cv::VideoCapture cap(video_filepath_);

        if (!cap.isOpened())
        {
            LOG(ERROR) << "Error: Could not open video.";
            return std::unexpected(IntrinsicsEstimator::Error::kNotOpenFile);
        }

        size_t width = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        size_t height = static_cast<size_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

        Eigen::Matrix3d K;
        K << fx_, 0, cx_, 0, fy_, cy_, 0, 0, 1;

        return Intrinsics{.K = K, .width = width, .height = height};
    }

    std::expected<Intrinsics, IntrinsicsEstimator::Error> IntrinsicsEstimator::FromJsonFile(const std::string &filepath)
    {
        std::ifstream file(filepath);
        if (!file.is_open())
        {
            return std::unexpected(Error::kNotOpenFile);
        }

        nlohmann::json json_data;
        file >> json_data;

        Intrinsics intrinsics;

        intrinsics.width = json_data["width"].get<size_t>();
        intrinsics.height = json_data["height"].get<size_t>();

        double fx = json_data["fx"].get<double>();
        double fy = json_data["fy"].get<double>();
        double cx = json_data["cx"].get<double>();
        double cy = json_data["cy"].get<double>();

        intrinsics.K = Eigen::Matrix3d::Identity();
        intrinsics.K(0, 0) = fx;
        intrinsics.K(1, 1) = fy;
        intrinsics.K(0, 2) = cx;
        intrinsics.K(1, 2) = cy;

        return intrinsics;
    }
}