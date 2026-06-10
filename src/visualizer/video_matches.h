#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

#include "algo/core.h"

namespace visualizer
{
    void VisualizeVideoMatches(const std::vector<algo::FrameMatch> &frames_match,
                               const std::vector<algo::FrameData> &frames_data,
                               int n_features_shown,
                               int delay_ms = 30);
}