#pragma once

#include <functional>
#include <optional>

#include <asio/any_io_executor.hpp>

#include "core/observable.h"
#include "algo/contracts/i_frame_processor.h"
#include "algo/scene_graph/relocalizer.h"
#include "controller/keyframe_controller.h"
#include "algo/scene_graph/world_sequence_builder.h"
#include "algo/scene_graph/world.h"
#include "services/contracts/i_frame_provider.h"
#include "model/slam_snapshot.h"
#include "model/slam_state.h"

namespace model
{
    class OnlineSlamModel
    {
    public:
        OnlineSlamModel(services::IFrameProvider &frame_provider,
                        algo::IFrameProcessor &frame_processor,
                        controller::KeyFrameController &keyframe_controller,
                        algo::WorldSequenceBuilder &world_sequence_builder,
                        algo::Relocalizer &relocalizer);

        void Subscribe(asio::any_io_executor executor, std::function<void(SlamSnapshot &&)> on_snapshot);
        void Run();

    private:
        // TODO: Model the transitioning of states to be testable.
        SlamState TransitOnRelocalize(const algo::FrameData &frame_data);
        SlamState TransitOnLocalize(const algo::FrameData &frame_data);
        SlamState TransitOnInitLocalize(const algo::FrameData &frame_data);

        services::IFrameProvider &frame_provider_;
        algo::IFrameProcessor &frame_processor_;
        controller::KeyFrameController &keyframe_controller_;
        algo::WorldSequenceBuilder &world_sequence_builder_;
        algo::Relocalizer &relocalizer_;
        algo::World world_;
        SlamState state_ = SlamState::kIdle;
        core::Observable<SlamSnapshot> snapshots_;
    };
}
