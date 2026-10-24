#pragma once

#include <optional>
#include <string>

#include <opencv2/videoio.hpp>

#include "algo/core.h"
#include "services/contracts/i_frame_provider.h"

namespace services
{
    class VideoFrameProvider : public IFrameProvider
    {
    public:
        explicit VideoFrameProvider(const std::string &video_filepath);

        std::optional<Frame> Next() override;

    private:
        cv::VideoCapture capture_;
        algo::FrameID next_id_ = 0;
    };
}
