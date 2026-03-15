#pragma once

#include <expected>

#include "core.h"
#include "i_features_detector.h"

namespace algo
{
    class VideoProcessor
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        VideoProcessor(IFeaturesDetector &detector, const size_t skip_frames) : skip_frames_(skip_frames), detector_(detector) {}
        std::expected<VideoFrameData, Error> ProcessVideo(std::string video_file, bool debug = false);

    private:
        const size_t skip_frames_;
        IFeaturesDetector &detector_;
    };
}