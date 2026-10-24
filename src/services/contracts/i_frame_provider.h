#pragma once

#include <optional>

#include <opencv2/core.hpp>

#include "algo/core.h"

namespace services
{
    struct Frame
    {
        algo::FrameID id;
        cv::Mat image;
    };

    class IFrameProvider
    {
    public:
        virtual ~IFrameProvider() = default;

        virtual std::optional<Frame> Next() = 0;
    };
}
