#include "features_matcher.h"

#include <optional>
#include <ranges>

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

namespace algo
{
    std::vector<FeatureMatch> FeaturesMatcher::GetMatch(const ImageFeatures &if1, const ImageFeatures &if2)
    {
        if (if1.descriptors.cols() == 0 || if2.descriptors.cols() < 2)
        {
            return {};
        }

        cv::Mat d1, d2;
        cv::eigen2cv(if1.descriptors.transpose().eval(), d1);
        cv::eigen2cv(if2.descriptors.transpose().eval(), d2);

        using KnnMatches = std::vector<cv::DMatch>;
        std::vector<KnnMatches> descriptors_match;
        descriptors_match.reserve(d1.rows);
        matcher_->knnMatch(d1, d2, descriptors_match, 2);

        // clang-format off
        std::vector<FeatureMatch> good_frames_match = descriptors_match 
                | std::views::filter(
                    [thres = matching_thres_ratio_](const KnnMatches &matches){
                    assert(matches.size() == 2);
                    const float quality_ratio = matches.front().distance / matches.back().distance; 
                    return quality_ratio <= thres; 
                })
                | std::views::transform([](const KnnMatches &matches) -> FeatureMatch { 
                    auto good_match = matches.front();
                    return FeatureMatch{.feature_query_idx = good_match.queryIdx,
                                        .feature_train_idx = good_match.trainIdx,
                                        .distance = good_match.distance};
                })
                | std::ranges::to<std::vector<FeatureMatch>>();
        // clang-format on

        return good_frames_match;
    }
}