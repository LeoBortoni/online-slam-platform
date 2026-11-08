#include "algo/intrinsics.h"

#include <expected>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace algo
{
    std::expected<Intrinsics, Intrinsics::Error> Intrinsics::FromJsonFile(const std::string &filepath)
    {
        std::ifstream file(filepath);
        if (!file.is_open())
        {
            return std::unexpected(Error::kNotOpenFile);
        }

        nlohmann::json json_data;
        file >> json_data;

        Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
        K(0, 0) = json_data["fx"].get<double>();
        K(1, 1) = json_data["fy"].get<double>();
        K(0, 2) = json_data["cx"].get<double>();
        K(1, 2) = json_data["cy"].get<double>();

        std::vector<double> distortion;
        if (json_data.contains("distortion"))
        {
            distortion = json_data["distortion"].get<std::vector<double>>();
        }

        return Intrinsics(K, json_data["width"].get<size_t>(), json_data["height"].get<size_t>(), std::move(distortion));
    }
}
