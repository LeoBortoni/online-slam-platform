#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

#include <algo/core.h>

namespace algo
{
    // The knn matches.
    using KnnMatches = std::vector<cv::DMatch>;

    // TODO: loop closure
    // TODO: Because ORB is the detector, the matcher must be NORM_HAMMING (?)
    VideoDescriptorsMatches MatchVideoKeypoints(const VideoFrameData &video_frame_data, const float matching_thres_ratio = 0.75f);

    void VisualizeVideoMatches(const VideoFrameData &frames, const VideoDescriptorsMatches &matches, int delay_ms = 30);
}