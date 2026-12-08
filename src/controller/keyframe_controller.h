#pragma once

#include "controller/i_controller.h"

#include <optional>
#include <cassert>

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

            auto keyframe = keymatch_selector_.Append(frame_data);
            if (!keyframe)
            {
                keyframe_miss_++;
                if (keyframe_miss_ >= kKeyframePatience)
                {
                    is_broken_ = true;
                }
            }
            else
            {
                keyframe_miss_ = 0;
            }

            return keyframe;
        }

        void SetReference(const algo::FrameData &reference)
        {
            reference_ = reference;
            keymatch_selector_.SetReference(reference);
            keyframe_miss_ = 0;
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
        const int kKeyframePatience = 30; // TODO: think if it should be computed in seconds
        int keyframe_miss_ = 0;

        bool is_broken_ = false;
    };
}
