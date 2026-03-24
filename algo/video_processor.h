#pragma once

#include <expected>

#include "core.h"
#include "contracts/i_frame_processor.h"

namespace algo
{
    class VideoProcessor
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        VideoProcessor(IFrameProcessor &frame_processor, const size_t skip_frames) : skip_frames_(skip_frames), frame_processor_(frame_processor) {}
        std::expected<std::vector<FrameData>, Error> ProcessVideo(std::string video_file);

    private:
        const size_t skip_frames_;
        IFrameProcessor &frame_processor_;
    };
}