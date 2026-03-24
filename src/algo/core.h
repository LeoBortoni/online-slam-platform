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

    // Each col is a feature description
    using Descriptors = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

    struct ImageFeatures
    {
        Descriptors descriptors;
        std::vector<FeaturePoint> feature_pts;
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
        ImageFeatures frame_features;
        cv::Mat frame;
        FrameID id;
    };

    struct FeatureMatch
    {
        int feature_query_idx{-1};
        int feature_train_idx{-1};
        float distance;
    };

    struct FrameMatch
    {
        FrameID query_frame;
        FrameID train_frame;
        std::vector<FeatureMatch> features_match;
    };
}