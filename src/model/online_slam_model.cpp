#include "model/online_slam_model.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <glog/logging.h>

#include "algo/frames_observation.h"
#include "model/world_update.h"

namespace model
{
    OnlineSlamModel::OnlineSlamModel(services::IFrameProvider &frame_provider,
                                     algo::IFrameProcessor &frame_processor,
                                     controller::KeyFrameController &keyframe_controller,
                                     algo::WorldSequenceBuilder &world_sequence_builder,
                                     algo::Relocalizer &relocalizer)
        : frame_provider_(frame_provider),
          frame_processor_(frame_processor),
          keyframe_controller_(keyframe_controller),
          world_sequence_builder_(world_sequence_builder),
          relocalizer_(relocalizer)
    {
    }

    void OnlineSlamModel::Subscribe(asio::any_io_executor executor, std::function<void(SlamSnapshot &&)> on_snapshot)
    {
        snapshots_.Subscribe(std::move(executor), std::move(on_snapshot));
    }

    void OnlineSlamModel::Run()
    {
        if (state_ == SlamState::kIdle)
        {
            LOG(INFO) << fmt::format("Online SLAM state {} -> {}", ToString(state_), ToString(SlamState::kInitializing));
            state_ = SlamState::kInitializing;
        }

        const auto transit_to = [this](SlamState next, algo::FrameID frame_id)
        {
            if (next != state_)
            {
                LOG(INFO) << fmt::format("Online SLAM state {} -> {} at frame {}", ToString(state_), ToString(next), frame_id);
            }

            state_ = next;
        };

        const auto take_world_update = [this](const std::vector<algo::FrameID> &previous_nodes)
        {
            std::vector<algo::FrameID> new_nodes;
            std::ranges::set_difference(world_.ListAllNodes(), previous_nodes, std::back_inserter(new_nodes));
            return TakeWorldUpdate(world_, new_nodes);
        };

        while (std::optional<services::Frame> frame = frame_provider_.Next())
        {
            algo::ProcessedFrame processed = frame_processor_.ProcessFrame(frame->image, frame->id);
            const std::vector<algo::FrameID> previous_nodes = world_.ListAllNodes();

            if (state_ == SlamState::kInitializing)
            {
                transit_to(TransitOnInitLocalize(processed.frame_data), frame->id);
                snapshots_.Publish(SlamSnapshot{.frame = services::Frame{.id = frame->id, .image = std::move(processed.image)},
                                                .state = state_,
                                                .world_update = take_world_update(previous_nodes)});
                continue;
            }

            if (state_ == SlamState::kRunning)
            {
                transit_to(TransitOnLocalize(processed.frame_data), frame->id);
            }

            if (state_ == SlamState::kLost)
            {
                transit_to(TransitOnRelocalize(processed.frame_data), frame->id);
            }

            snapshots_.Publish(SlamSnapshot{.frame = services::Frame{.id = frame->id, .image = std::move(processed.image)},
                                            .state = state_,
                                            .world_update = take_world_update(previous_nodes)});
        }

        LOG(INFO) << fmt::format("Online SLAM finished with {} nodes", world_.AllNodes().size());
    }

    SlamState OnlineSlamModel::TransitOnInitLocalize(const algo::FrameData &frame_data)
    {
        if (!keyframe_controller_.HasReference())
        {
            keyframe_controller_.SetReference(frame_data);
            return SlamState::kInitializing;
        }

        std::optional<algo::FrameMatch> keyframe = keyframe_controller_.Append(frame_data);

        if (keyframe_controller_.IsBroken())
        {
            keyframe_controller_.SetReference(frame_data);
            return SlamState::kInitializing;
        }

        if (!keyframe)
        {
            return SlamState::kInitializing;
        }

        const algo::FramesObsevationMatches match =
            algo::ToFramesObservationMatches(*keyframe, keyframe_controller_.GetReference().frame_features, frame_data.frame_features);
        keyframe_controller_.SetReference(frame_data);

        if (!world_sequence_builder_.Add(world_, match))
        {
            LOG(INFO) << fmt::format("Online SLAM initialization failed at frame {}: keyframe {} -> {} could not initialize the world, restarting from frame {}",
                                     frame_data.id, keyframe->frame1, keyframe->frame2, frame_data.id);
            return SlamState::kInitializing;
        }

        return SlamState::kRunning;
    }

    SlamState OnlineSlamModel::TransitOnLocalize(const algo::FrameData &frame_data)
    {
        if (!keyframe_controller_.HasReference())
        {
            keyframe_controller_.SetReference(frame_data);
            return SlamState::kRunning;
        }

        std::optional<algo::FrameMatch> keyframe = keyframe_controller_.Append(frame_data);

        if (keyframe_controller_.IsBroken())
        {
            return SlamState::kLost;
        }

        if (!keyframe)
        {
            return SlamState::kRunning;
        }

        const algo::FramesObsevationMatches match =
            algo::ToFramesObservationMatches(*keyframe, keyframe_controller_.GetReference().frame_features, frame_data.frame_features);

        if (!world_sequence_builder_.Add(world_, match))
        {
            LOG(INFO) << fmt::format("Online SLAM lost at frame {}: keyframe {} -> {} could not extend the world",
                                     frame_data.id, keyframe->frame1, keyframe->frame2);
            return SlamState::kLost;
        }

        keyframe_controller_.SetReference(frame_data);
        return SlamState::kRunning;
    }

    SlamState OnlineSlamModel::TransitOnRelocalize(const algo::FrameData &frame_data)
    {
        if (relocalizer_.Relocalize(world_, keyframe_controller_.GetReference(), frame_data))
        {
            keyframe_controller_.SetReference(frame_data);
            return SlamState::kRunning;
        }

        return SlamState::kLost;
    }
}
