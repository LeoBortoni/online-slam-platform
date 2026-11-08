#pragma once

#include <opencv2/core.hpp>

#include "core.h"
#include "algo/intrinsics.h"
#include "contracts/i_features_detector.h"
#include "contracts/i_frame_processor.h"

namespace algo
{
    class FrameProcessor : public IFrameProcessor
    {
    public:
        FrameProcessor(IFeaturesDetector &detector, const Intrinsics &intrinsics, bool debug = false);
        ProcessedFrame ProcessFrame(const cv::Mat &frame, FrameID id) override;

    private:
        IFeaturesDetector &detector_;
        cv::Mat undistort_map_1_;
        cv::Mat undistort_map_2_;
        bool debug_{false};
    };
}
