#pragma once

#include "controller/i_controller.h"

#include <optional>
#include <cassert>

#include <glog/logging.h>
#include <fmt/format.h>

#include "algo/key_match_selector.h"

namespace controller
{
    class KeyFrameController : public IController
    {
    public:
        KeyFrameController(algo::KeyMatchSelector &keymatch_selector) : keymatch_selector_(keymatch_selector) {}

        std::optional<algo::FrameMatch> Append(const algo::FrameData &frame_data)
        {
            assert(!is_broken_);

            auto keymatch_result = keymatch_selector_.Append(frame_data);

            if (keymatch_result.matches < kMinKeymatches)
            {
                LOG(INFO) << fmt::format("Reference lost at Frame {}: {} matches, min {}", frame_data.id, keymatch_result.matches, kMinKeymatches);
                is_broken_ = true;
            }

            return keymatch_result.frame_match;
        }

        void SetReference(const algo::FrameData &reference)
        {
            reference_ = reference;
            keymatch_selector_.SetReference(reference);
            is_broken_ = false;
        }

        algo::FrameData GetReference()
        {
            assert(reference_);
            return *reference_;
        }
        bool HasReference() { return reference_.has_value(); }
        bool IsBroken() override { return is_broken_; }

    private:
        algo::KeyMatchSelector &keymatch_selector_;
        std::optional<algo::FrameData> reference_;
        const int kMinKeymatches = 200;

        bool is_broken_ = false;
    };
}
