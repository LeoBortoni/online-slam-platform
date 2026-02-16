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

    struct Track
    {
        cv::Point3f pt_3d;
        std::map<FrameID, KeyPointID> observations;
    };

    struct ReconstructionMap
    {
        std::map<FrameID, CameraPose> camera_poses;
        std::map<TrackID, Track> tracks;
    };

    struct FrameData
    {
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
        cv::Mat frame;
        FrameID id;
    };

    using VideoFrameData = std::vector<FrameData>;

    // Amount of matches between a frame pair
    struct FramePairMatches
    {
        FrameID query_frame;
        FrameID train_frame;
        std::vector<cv::DMatch> keypoint_matches;
    };

    // for each frame-pair that has description at all, a vector of all the matches between the frame-pair
    struct VideoDescriptorsMatches
    {
        std::vector<std::optional<FramePairMatches>> matches;
    };
}