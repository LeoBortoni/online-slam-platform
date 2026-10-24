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

        if (json_data.contains("distortion"))
        {
            intrinsics.distortion = json_data["distortion"].get<std::vector<double>>();
        }

        return intrinsics;
    }
}