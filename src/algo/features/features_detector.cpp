#include "features_detector.h"

#include <vector>
#include <optional>
#include <assert.h>
#include <ranges>

#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

#include "algo/converters.h"
#include "algo/core.h"

namespace algo
{
    std::optional<ImageFeatures> OrbFeauturesDetector::Detect(const cv::Mat &frame)
    {
        assert(frame.type() == CV_8UC1);

        std::vector<cv::KeyPoint> cv_keypoints;
        cv_keypoints.reserve(n_features_);
        cv::Mat cv_descriptors;

        detector_->detectAndCompute(frame, cv::noArray(), cv_keypoints, cv_descriptors);

        if (cv_keypoints.empty() || cv_descriptors.empty())
        {
            return std::nullopt;
        }

        ImageFeatures img_features;
        img_features.feature_pts.reserve(cv_keypoints.size());

        std::ranges::transform(cv_keypoints, std::back_inserter(img_features.feature_pts), FromCv);

        img_features.descriptors.reserve(cv_descriptors.rows);
        for (int i = 0; i < cv_descriptors.rows; ++i)
        {
            Descriptor descriptor;
            cv::cv2eigen(cv_descriptors.row(i), descriptor.description);
            img_features.descriptors.push_back(std::move(descriptor));
        }

        return img_features;
    }
}