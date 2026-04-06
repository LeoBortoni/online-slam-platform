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

    using Descriptor = Eigen::RowVector<uint8_t, Eigen::Dynamic>;

    struct Track
    {
        TrackID id;
        Eigen::Vector3d pt3d;
        Descriptor representative_descriptor;
    };

    struct CovisibilityEdge
    {
        FrameID target_node;
        size_t shared_tracks_count;
    };

    struct FeatureObservation
    {
        TrackID track_id;
        Eigen::Vector2d pt2d;
    };

    class SceneNode
    {
    public:
        SceneNode() = delete;
        SceneNode(FrameID id, CameraPose pose) : id_(id), pose_(pose) {}

    public:
        FrameID id_;
        CameraPose pose_;
        std::vector<FeatureObservation> observations;
        std::map<FrameID, CovisibilityEdge> covisible_nodes;
    };
}