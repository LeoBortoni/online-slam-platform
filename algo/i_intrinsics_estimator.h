#pragma once

#include <string>
#include <expected>

#include "core.h"

namespace algo
{
    class IIntrinsicsEstimator
    {
    public:
        virtual ~IIntrinsicsEstimator() = default;

        enum class Error
        {
            kNotOpenFile
        };

        virtual std::expected<Intrinsics, Error> GetIntrinsics() = 0;
    };

    class DefaultIntrinsics : public IIntrinsicsEstimator
    {
    public:
        DefaultIntrinsics(std::string video_filepath) : video_filepath_(std::move(video_filepath)) {}
        std::expected<Intrinsics, Error> GetIntrinsics() override;

    private:
        std::string video_filepath_;
    };

    class GivenIntrinsics : IIntrinsicsEstimator
    {
    public:
        GivenIntrinsics(std::string video_filepath,
                        double fx,
                        double fy,
                        double cx,
                        double cy) : video_filepath_(video_filepath),
                                     fx_(fx),
                                     fy_(fy),
                                     cx_(cx),
                                     cy_(cy) {}
        std::expected<Intrinsics, Error> GetIntrinsics() override;

    private:
        std::string video_filepath_;
        double fx_, fy_, cx_, cy_;
    };
}