#pragma once

#include <string>
#include <expected>

#include "core.h"

namespace algo
{
    class DefaultIntrinsics
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        DefaultIntrinsics(std::string video_filepath) : video_filepath_(std::move(video_filepath)) {}
        std::expected<Intrinsics, Error> GetIntrinsics();

    private:
        std::string video_filepath_;
    };

    class IntrinsicsEstimator
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        IntrinsicsEstimator(std::string video_filepath,
                            double fx,
                            double fy,
                            double cx,
                            double cy) : video_filepath_(video_filepath),
                                         fx_(fx),
                                         fy_(fy),
                                         cx_(cx),
                                         cy_(cy) {}
        std::expected<Intrinsics, Error> GetIntrinsics();

        static std::expected<Intrinsics, Error> FromJsonFile(const std::string &filepath);

    private:
        std::string video_filepath_;
        double fx_, fy_, cx_, cy_;
    };
}