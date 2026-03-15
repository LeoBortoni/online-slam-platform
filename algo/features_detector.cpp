#include "i_features_detector.h"

#include <vector>
#include <opencv2/opencv.hpp>
#include <optional>
#include <assert.h>

namespace algo
{
    std::optional<IFeaturesDetector::Result> OrbFeauturesDetector::Detect(const cv::Mat &frame)
    {
        assert(frame.type() == CV_8UC1);

        IFeaturesDetector::Result res{.keypoints{n_features_}};
        detector_->detectAndCompute(frame, cv::noArray(),
                                    res.keypoints,
                                    res.descriptors);

        if (res.descriptors.empty())
        {
            return std::nullopt;
        }

        return res;
    }
}