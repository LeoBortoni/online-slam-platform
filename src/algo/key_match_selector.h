#pragma once

#include <optional>

#include "core.h"
#include "contracts/i_features_matcher.h"
#include "algo/odometry/keyframe_selector.h"

namespace algo
{
    struct KeyMatchResult
    {
        std::optional<FrameMatch> frame_match;
        int matches;
    };
    class KeyMatchSelector
    {
    public:
        KeyMatchSelector(IFeaturesMatcher &features_matcher, KeyFrameCriteria criteria, std::optional<double> max_track_loss)
            : features_matcher_(features_matcher), criteria_(criteria), max_track_loss_(max_track_loss) {}

        KeyMatchResult Append(const FrameData &frame);
        void SetReference(FrameData reference)
        {
            reference_ = std::move(reference);
            reference_peak_tracks_ = 0;
        }

    private:
        bool AreTracksDecayed(int candidate_count);
        IFeaturesMatcher &features_matcher_;
        KeyFrameCriteria criteria_;
        std::optional<double> max_track_loss_;
        std::optional<FrameData> reference_;
        int reference_peak_tracks_ = 0;
    };
}
