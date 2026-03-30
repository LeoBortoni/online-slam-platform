#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

#include "core.h"

namespace algo
{
    inline cv::KeyPoint ToCv(const FeaturePoint &feature_pt)
    {
        auto to_float = [](const double &v)
        { return static_cast<float>(v); };

        return cv::KeyPoint(to_float(feature_pt.x),
                            to_float(feature_pt.y),
                            to_float(feature_pt.size),
                            to_float(feature_pt.angle),
                            to_float(feature_pt.response),
                            feature_pt.octave,
                            feature_pt.class_id);
    }

    inline FeaturePoint FromCv(const cv::KeyPoint &cv_kp)
    {
        auto to_double = [](const float &v)
        { return static_cast<double>(v); };

        return {to_double(cv_kp.pt.x),
                to_double(cv_kp.pt.y),
                to_double(cv_kp.size),
                to_double(cv_kp.angle),
                to_double(cv_kp.response),
                cv_kp.octave,
                cv_kp.class_id};
    }
}