#include "video_features_matcher.h"

#include <vector>

#include "core.h"

namespace algo
{
    VideoFeaturesMatcher::VideoMatches VideoFeaturesMatcher::MatchesFromVideo(const std::vector<FrameData> &frames_data)
    {
        VideoFeaturesMatcher::VideoMatches feature_matches;
        feature_matches.reserve(frames_data.size());

        for (int i = 0; i < frames_data.size() - 1; i++)
        {
            auto fd_1 = frames_data[i];
            auto fd_2 = frames_data[i + 1];

            std::optional<FeatureMatch> fm = features_matcher_.GetMatch(fd_1.frame_features, fd_2.frame_features);

            if (fm.has_value())
            {
                feature_matches.emplace_back(std::move(*fm));
            }
            else
            {
                feature_matches.emplace_back(std::nullopt);
            }
        }

        return feature_matches;
    }
}