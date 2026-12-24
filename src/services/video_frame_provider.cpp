#include "services/video_frame_provider.h"

#include <glog/logging.h>
#include <fmt/format.h>

namespace services
{
    VideoFrameProvider::VideoFrameProvider(const std::string &video_filepath)
        : capture_(video_filepath)
    {
        if (!capture_.isOpened())
        {
            LOG(ERROR) << fmt::format("Could not open video {}", video_filepath);
        }

        capture_.set(cv::CAP_PROP_ORIENTATION_AUTO, 1);
    }

    std::optional<Frame> VideoFrameProvider::Next()
    {
        cv::Mat image;

        if (!capture_.read(image) || image.empty())
        {
            return std::nullopt;
        }

        return Frame{.id = next_id_++, .image = std::move(image)};
    }
}
