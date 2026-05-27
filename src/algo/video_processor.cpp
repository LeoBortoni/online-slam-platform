#include <vector>
#include <opencv2/opencv.hpp>
#include <expected>
#include <memory>
#include <ranges>

#include "core.h"
#include "video_processor.h"
#include "converters.h"

namespace algo
{
    std::expected<std::vector<FrameData>, VideoProcessor::Error> VideoProcessor::ProcessVideo(std::string video_file)
    {
        cv::VideoCapture cap(video_file);

        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video." << std::endl;
            return std::unexpected(Error::kNotOpenFile);
        }

        cv::Mat frame;
        std::vector<FrameData> result;
        int i = -1;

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

            auto res = frame_processor_.ProcessFrame(frame, static_cast<FrameID>(i));

            if (res.has_value())
            {
                result.emplace_back(std::move(*res));
            }
        }

        return result;
    }

}