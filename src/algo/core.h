#pragma once

#include <vector>
#include <optional>
#include <map>
#include <unordered_map>
#include <memory>
#include <cassert>

#include <opencv2/opencv.hpp>
#include <Eigen/Core>

#include "algo/camera_pose.h"

namespace algo
{
    template <typename Key, typename Value>
    using Map = std::unordered_map<Key, Value>;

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

    using FrameID = size_t;
    using TrackID = size_t;
    using FeatureIdx = size_t;

    struct Descriptor
    {
        using Description = Eigen::RowVector<uint8_t, Eigen::Dynamic>;
        Description description;

        bool operator==(const Descriptor &other) const
        {
            return description.size() == other.description.size() && description == other.description;
        }
    };

    using Descriptors = std::vector<Descriptor>;

    struct Observation
    {
        FrameID id;
        Eigen::Vector2d pt2d;
        Descriptor descriptor;

        bool operator==(const Observation &) const = default;
    };

    struct Node
    {
        FrameID id;
        CameraPose pose;
        std::map<TrackID, Observation> observations;

        bool operator==(const Node &) const = default;
    };

    struct Track
    {
        TrackID id;
        Eigen::Vector3d pt3d;
        std::vector<FrameID> observers;

        bool operator==(const Track &) const = default;
    };

    using Nodes = Map<FrameID, Node>;
    using Tracks = Map<TrackID, Track>;

    struct NovelTrack
    {
        Eigen::Vector3d pt3d;
        std::vector<Observation> observations;
    };

    struct ImageFeatures
    {
        Descriptors descriptors;
        std::vector<FeaturePoint> feature_pts;

        Descriptor DescriptorAt(FeatureIdx index) const
        {
            assert(index < descriptors.size());
            return descriptors[index];
        }
    };

    struct Intrinsics
    {
        Eigen::Matrix3d K;
        size_t width;
        size_t height;
        std::vector<double> distortion;
    };

    struct FrameData
    {
        ImageFeatures frame_features;
        FrameID id;
    };

    struct ProcessedFrame
    {
        cv::Mat image;
        std::optional<FrameData> frame_data;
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
}