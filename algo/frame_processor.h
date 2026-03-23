#pragma once

#include <optional>

#include "core.h"
#include "contracts/i_features_detector.h"
#include "contracts/i_frame_processor.h"

namespace algo
{
    class FrameProcessor : public IFrameProcessor
    {
    public:
        FrameProcessor(IFeaturesDetector &detector, bool debug = false) : detector_(detector), debug_(debug) {}
        std::optional<FrameData> ProcessFrame(const cv::Mat &frame) override;

    private:
        IFeaturesDetector &detector_;
        bool debug_{false};
        size_t curr_frame_idx_{0};
    };
}