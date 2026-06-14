#pragma once

#include <vector>
#include <optional>
#include <map>
#include <memory>

#include <opencv2/opencv.hpp>
#include <Eigen/Core>

namespace algo
{
    struct FeaturePoint
    {
        double x;
        double y;
        double size = 0.0;
        double angle = -1.0;
        double response = 0.0;
        int octave = 0;
        int class_id = -1;
    };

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
    using FeatureIdx = size_t;

    struct FrameData
    {
        ImageFeatures frame_features;
        cv::Mat frame;
        FrameID id;
    };

    struct FeatureMatch
    {
        int feature_1_idx{-1};
        int feature_2_idx{-1};
        float distance;
    };

    struct FrameMatch
    {
        FrameID frame1;
        FrameID frame2;
        std::vector<FeatureMatch> features_match;
    };

    using Descriptor = Eigen::RowVector<uint8_t, Eigen::Dynamic>;

    struct Track
    {
        TrackID id;
        Eigen::Vector3d pt3d;
        Descriptor representative_descriptor;
    };

    struct FramesObsevation
    {
        FrameID frame1_id;
        FrameID frame2_id;
        Eigen::Matrix2Xd pts2d_1;
        Eigen::Matrix2Xd pts2d_2;
        Descriptor d1;
        Descriptor d2;
    };
}