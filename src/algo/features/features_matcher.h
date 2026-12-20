#pragma once

#include "algo/contracts/i_features_matcher.h"

#include <optional>

#include <opencv2/opencv.hpp>

#include "algo/core.h"

namespace algo
{
    class FeaturesMatcher : public IFeaturesMatcher
    {
    public:
        FeaturesMatcher(const float matching_thres_ratio = 0.8) : matching_thres_ratio_(matching_thres_ratio)
        {
            matcher_ = cv::BFMatcher::create(cv::NORM_HAMMING, false);
        }

        std::vector<FeatureMatch> GetMatch(const ImageFeatures &if1, const ImageFeatures &if2) const override;

    private:
        cv::Ptr<cv::BFMatcher> matcher_;
        const float matching_thres_ratio_;
    };
}