#include <vector>
#include <opencv2/opencv.hpp>
#include <expected>
#include <memory>

#include "core.h"
#include "video_processor.h"

namespace algo
{
    std::expected<VideoFrameData, VideoProcessor::Error> VideoProcessor::ProcessVideo(std::string video_file)
    {
        cv::VideoCapture cap(video_file);

        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video." << std::endl;
            return std::unexpected(Error::kNotOpenFile);
        }

        cv::Mat frame;
        VideoFrameData result;
        int i = 0;

        while (true)
        {
            cap.read(frame);
            if (frame.empty())
            {
                std::cout << "Video finished" << std::endl;
                break;
            }

            if ((++i % skip_frames_) != 0)
            {
                continue;
            }

            auto res = frame_processor_.ProcessFrame(frame);
            if (res.has_value())
            {
                result.video_frame_data.emplace_back(std::move(*res));
            }
        }

        return result;
    }

}