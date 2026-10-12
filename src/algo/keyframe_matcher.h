#pragma once

#include <vector>

#include "core.h"
#include "contracts/i_features_matcher.h"
#include "algo/odometry/keyframe_selector.h"

namespace algo
{
    class KeyFrameMatcher
    {
    public:
        KeyFrameMatcher(IFeaturesMatcher &features_matcher, KeyFrameCriteria criteria)
            : features_matcher_(features_matcher), criteria_(criteria) {}

        std::vector<FrameMatch> MatchesFromVideo(const std::vector<FrameData> &frames_data);

    private:
        IFeaturesMatcher &features_matcher_;
        KeyFrameCriteria criteria_;
    };
}
