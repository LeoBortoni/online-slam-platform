#pragma once

#include <vector>
#include <optional>
#include <map>
#include <opencv2/opencv.hpp>
#include <Eigen/Core>

namespace algo
{
    struct FeaturePoint
    {
        float x;
        float y;
        float size = 0.0f;
        float angle = -1.0f;
        float response = 0.0f;
        int octave = 0;
        int class_id = -1;
    };

    struct Descriptors
    {
        using DescriptorMatrix = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
        DescriptorMatrix descriptors;
    };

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
        std::vector<FeaturePoint> feature_pts;
        Descriptors descriptors;
        cv::Mat frame;
        FrameID id;
    };

    struct VideoFrameData
    {
        std::vector<FrameData> video_frame_data;
    };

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