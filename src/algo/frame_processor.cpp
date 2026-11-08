#include "frame_processor.h"

#include <ranges>

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

#include "core.h"
#include "converters.h"

namespace algo
{
    namespace
    {
        void ShowDebugFrame(const cv::Mat &frame, const std::optional<ImageFeatures> &data, int delay_ms = 10)
        {
            if (frame.empty())
                return;

            cv::Mat output_img;

            if (data)
            {
                std::vector<cv::KeyPoint> kps;
                kps.reserve(data->feature_pts.size());
                std::ranges::transform(data->feature_pts, std::back_inserter(kps), ToCv);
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
    }

    FrameProcessor::FrameProcessor(IFeaturesDetector &detector, const Intrinsics &intrinsics, bool debug)
        : detector_(detector), debug_(debug)
    {
        if (intrinsics.Distortion().empty())
        {
            return;
        }

        cv::Mat camera_matrix;
        cv::eigen2cv(intrinsics.K(), camera_matrix);
        const cv::Size image_size(static_cast<int>(intrinsics.Width()), static_cast<int>(intrinsics.Height()));

        cv::initUndistortRectifyMap(camera_matrix, intrinsics.Distortion(), cv::Mat(), camera_matrix,
                                    image_size, CV_16SC2, undistort_map_1_, undistort_map_2_);
    }

    ProcessedFrame FrameProcessor::ProcessFrame(const cv::Mat &frame, FrameID id)
    {
        cv::Mat image;

        if (undistort_map_1_.empty())
        {
            image = frame;
        }
        else
        {
            cv::remap(frame, image, undistort_map_1_, undistort_map_2_, cv::INTER_LINEAR);
        }

        cv::Mat frame_gray;
        cv::cvtColor(image, frame_gray, cv::COLOR_BGR2GRAY);
        auto img_features = detector_.Detect(frame_gray);

        if (debug_)
        {
            ShowDebugFrame(image, img_features);
        }

        if (!img_features.has_value())
        {
            return ProcessedFrame{.image = std::move(image), .frame_data = std::nullopt};
        }

        return ProcessedFrame{.image = std::move(image),
                              .frame_data = FrameData{.frame_features = std::move(*img_features), .id = id}};
    }

}