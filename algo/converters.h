#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

#include "core.h"

namespace algo
{
    inline cv::KeyPoint ToCv(const FeaturePoint &feature_pt)
    {
        return cv::KeyPoint(feature_pt.x, feature_pt.y, feature_pt.size, feature_pt.angle, feature_pt.response, feature_pt.octave, feature_pt.class_id);
    }

    inline FeaturePoint FromCv(const cv::KeyPoint &cv_kp)
    {
        return {cv_kp.pt.x, cv_kp.pt.y, cv_kp.size, cv_kp.angle, cv_kp.response, cv_kp.octave, cv_kp.class_id};
    }
}