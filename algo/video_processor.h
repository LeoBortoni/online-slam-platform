#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include <expected>
#include "algo/core.h"

namespace algo
{
    inline void ShowDebugFrame(const cv::Mat &frame, const FrameData &data, int delay_ms = 1)
    {
        if (frame.empty())
            return;

        cv::Mat output_img;
        cv::drawKeypoints(frame, data.keypoints, output_img,
                          cv::Scalar(0, 255, 0), cv::DrawMatchesFlags::DEFAULT);

        cv::imshow("Debug View", output_img);

        cv::waitKey(delay_ms);
    }

    class VideoProcessor
    {
    public:
        enum class Error
        {
            kNotOpenFile
        };

        VideoProcessor(const size_t skip_frames, const size_t n_features) : skip_frames_(skip_frames), n_features_(n_features) {}

        std::expected<VideoFrameData, Error> ProcessVideo(std::string video_file, bool debug = false)
        {
            cv::VideoCapture cap(video_file);

            if (!cap.isOpened())
            {
                std::cerr << "Error: Could not open video." << std::endl;
                return std::unexpected(Error::kNotOpenFile);
            }

            auto detector = cv::ORB::create(n_features_);

            cv::Mat frame, frame_gray;
            cv::Mat frame_with_features;
            VideoFrameData result;

            int i = 0;
            size_t frame_idx = 0;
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

                FrameData frame_data{.keypoints{n_features_}, .id = frame_idx};
                cv::cvtColor(frame, frame_gray, cv::COLOR_BGR2GRAY);
                detector->detectAndCompute(frame_gray, cv::noArray(),
                                           frame_data.keypoints,
                                           frame_data.descriptors);
                if (debug)
                {
                    ShowDebugFrame(frame, frame_data);
                }

                if (!frame_data.descriptors.empty())
                {
                    frame.copyTo(frame_data.frame);
                    result.emplace_back(frame_data);
                }

                frame_idx++;
            }

            return result;
        }

    private:
        const size_t skip_frames_;
        const size_t n_features_;
    };

}