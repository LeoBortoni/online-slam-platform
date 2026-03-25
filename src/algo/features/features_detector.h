#pragma once

#include "algo/contracts/i_features_detector.h"

#include <vector>
#include <opencv2/opencv.hpp>
#include <optional>

#include "algo/core.h"

namespace algo
{
    class OrbFeauturesDetector : public IFeaturesDetector
    {
    public:
        OrbFeauturesDetector(size_t n_features)
        {
            n_features_ = n_features;
            detector_ = cv::ORB::create(n_features_);
        }

        std::optional<ImageFeatures> Detect(const cv::Mat &frame) override;

    private:
        size_t n_features_;
        cv::Ptr<cv::ORB> detector_;
    };
}