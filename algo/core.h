#pragma once

#include <vector>
#include <optional>
#include <map>
#include <opencv2/opencv.hpp>
#include <Eigen/Core>

namespace algo
{
    struct Intrinsics
    {
        Eigen::Matrix3d K;
        size_t width;
        size_t height;
    };

    struct CameraPose
    {
        Eigen::Matrix3d R;
        Eigen::Vector3d T;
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