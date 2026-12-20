#include "features_matcher.h"

#include <algorithm>
#include <optional>
#include <ranges>

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

namespace algo
{
    namespace
    {
        cv::Mat ToCvDescriptors(const std::vector<Descriptor> &descriptors)
        {
            const int rows = static_cast<int>(descriptors.size());
            const int cols = static_cast<int>(descriptors.front().description.cols());

            cv::Mat cv_descriptors(rows, cols, CV_8U);
            for (int i = 0; i < rows; ++i)
            {
                const Descriptor::Description &description = descriptors[i].description;
                std::copy(description.data(), description.data() + cols, cv_descriptors.ptr<uint8_t>(i));
            }

            return cv_descriptors;
        }
    }

    std::vector<FeatureMatch> FeaturesMatcher::GetMatch(const ImageFeatures &if1, const ImageFeatures &if2) const
    {
        if (if1.descriptors.empty() || if2.descriptors.size() < 2)
        {
            return {};
        }

        cv::Mat d1 = ToCvDescriptors(if1.descriptors);
        cv::Mat d2 = ToCvDescriptors(if2.descriptors);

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
                    return FeatureMatch{.feature_1_idx = good_match.queryIdx,
                                        .feature_2_idx = good_match.trainIdx,
                                        .distance = good_match.distance};
                })
                | std::ranges::to<std::vector<FeatureMatch>>();
        // clang-format on

        return good_frames_match;
    }
}