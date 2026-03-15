#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include <optional>

namespace algo
{
    class IFeaturesDetector
    {
    public:
        virtual ~IFeaturesDetector() = default;

        struct Result
        {
            std::vector<cv::KeyPoint> keypoints;
            cv::Mat descriptors;
        };

        virtual std::optional<Result> Detect(const cv::Mat &frame) = 0;
    };

    class OrbFeauturesDetector : public IFeaturesDetector
    {
    public:
        OrbFeauturesDetector(size_t n_features)
        {
            n_features_ = n_features;
            detector_ = cv::ORB::create(n_features_);
        }

        std::optional<Result> Detect(const cv::Mat &frame) override;

    private:
        size_t n_features_;
        cv::Ptr<cv::ORB> detector_;
    };
}