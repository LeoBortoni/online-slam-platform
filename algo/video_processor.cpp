#include <vector>
#include <opencv2/opencv.hpp>
#include <expected>
#include <memory>

#include "core.h"
#include "video_processor.h"

namespace algo
{
    void ShowDebugFrame(const cv::Mat &frame, const std::optional<IFeaturesDetector::Result> &data, int delay_ms = 1)
    {
        if (frame.empty())
            return;

        cv::Mat output_img;
        if (data)
        {
            cv::drawKeypoints(frame, data->keypoints, output_img,
                              cv::Scalar(0, 255, 0), cv::DrawMatchesFlags::DEFAULT);
        }
        else
        {

            cv::drawKeypoints(frame, {}, output_img,
                              cv::Scalar(0, 255, 0), cv::DrawMatchesFlags::DEFAULT);
        }

        cv::imshow("Debug View", output_img);

        cv::waitKey(delay_ms);
    }

    std::expected<VideoFrameData, VideoProcessor::Error> VideoProcessor::ProcessVideo(std::string video_file, bool debug)
    {
        cv::VideoCapture cap(video_file);

        if (!cap.isOpened())
        {
            std::cerr << "Error: Could not open video." << std::endl;
            return std::unexpected(Error::kNotOpenFile);
        }

        cv::Mat frame, frame_gray;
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

            cv::cvtColor(frame, frame_gray, cv::COLOR_BGR2GRAY);
            auto detection_result = detector_.Detect(frame_gray);

            if (debug)
            {
                ShowDebugFrame(frame, detection_result);
            }

            if (detection_result.has_value())
            {
                FrameData frame_data{
                    .keypoints = std::move(detection_result->keypoints),
                    .descriptors = std::move(detection_result->descriptors),
                    .frame = frame_gray,
                    .id = frame_idx};
                result.emplace_back(frame_data);
            }

            frame_idx++;
        }

        return result;
    }

}