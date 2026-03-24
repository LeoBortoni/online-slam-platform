#pragma once

#include <vector>

#include "core.h"
#include "contracts/i_features_matcher.h"

namespace algo
{
    class VideoFeaturesMatcher
    {
    public:
        using VideoMatches = std::vector<std::optional<FrameMatch>>;
        VideoFeaturesMatcher(IFeaturesMatcher &features_matcher) : features_matcher_(features_matcher) {}

        VideoMatches MatchesFromVideo(const std::vector<FrameData> &frames_data);

    private:
        IFeaturesMatcher &features_matcher_;
    };
}