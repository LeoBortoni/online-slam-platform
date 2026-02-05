#pragma once

#include <vector>
#include <optional>

#include <opencv2/opencv.hpp>

namespace algo
{
    struct FrameData
    {
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
        cv::Mat frame;
    };

    using VideoFrameData = std::vector<FrameData>;

    // Amount of matches between a frame pair
    using FramePairMatches = std::vector<cv::DMatch>;
    // for each frame-pair that has description at all, a vector of all the matches between the frame-pair
    using VideoDescriptorsMatches = std::vector<std::optional<FramePairMatches>>;
}