#pragma once

#include <expected>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace algo
{
    class Intrinsics
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        static std::expected<Intrinsics, Error> FromJsonFile(const std::string &filepath);

        Intrinsics(const Eigen::Matrix3d &K, size_t width, size_t height, std::vector<double> distortion = {})
            : K_(K), width_(width), height_(height), distortion_(std::move(distortion)) {}

        const Eigen::Matrix3d &K() const { return K_; }
        size_t Width() const { return width_; }
        size_t Height() const { return height_; }
        const std::vector<double> &Distortion() const { return distortion_; }

    private:
        Eigen::Matrix3d K_;
        size_t width_;
        size_t height_;
        std::vector<double> distortion_;
    };
}
