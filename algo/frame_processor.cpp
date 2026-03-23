#include "frame_processor.h"

#include <ranges>

#include <opencv2/opencv.hpp>

#include "core.h"
#include "converters.h"

namespace algo
{
    void ShowDebugFrame(const cv::Mat &frame, const std::optional<IFeaturesDetector::Result> &data, int delay_ms = 1)
    {
        if (frame.empty())
            return;

        cv::Mat output_img;
        std::vector<cv::KeyPoint> kps;
        kps.reserve(data->feature_pts.size());
        std::ranges::transform(data->feature_pts, std::back_inserter(kps), ToCv);

        if (data)
        {
            cv::drawKeypoints(frame, kps, output_img,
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

    std::optional<FrameData> FrameProcessor::ProcessFrame(const cv::Mat &frame)
    {
        cv::Mat frame_gray;
        cv::cvtColor(frame, frame_gray, cv::COLOR_BGR2GRAY);
        auto detection_result = detector_.Detect(frame_gray);

        if (debug_)
        {
            ShowDebugFrame(frame, detection_result);
        }

        if (!detection_result.has_value())
        {
            curr_frame_idx_++;
            return std::nullopt;
        }

        FrameData frame_data{
            .feature_pts = std::move(detection_result->feature_pts),
            .descriptors = std::move(detection_result->descriptors),
            .frame = frame_gray,
            .id = curr_frame_idx_};

        curr_frame_idx_++;
        return frame_data;
    }

}