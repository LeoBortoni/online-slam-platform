#pragma once

#include <vector>
#include <optional>
#include <map>
#include <opencv2/opencv.hpp>

namespace algo
{
    struct Camera
    {
        cv::Mat k;
        cv::Size size;
    };

    struct CameraPose
    {
        cv::Mat rot;
        cv::Mat t;
    };

    using FrameID = size_t;
    using TrackID = size_t;
    using KeyPointID = size_t;

    struct FrameData
    {
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
        cv::Mat frame;
        FrameID id;
    };

    using VideoFrameData = std::vector<FrameData>;

    struct FramePairMatches
    {
        FrameID query_frame;
        FrameID train_frame;
        std::vector<cv::DMatch> keypoint_matches;
    };

    struct VideoDescriptorsMatches
    {
        std::vector<std::optional<FramePairMatches>> matches;
    };
}