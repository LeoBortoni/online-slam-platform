#pragma once

#include <functional>
#include <memory>

#include <asio/any_io_executor.hpp>

#include "core/observable.h"
#include "algo/contracts/i_frame_processor.h"
#include "algo/key_match_selector.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_graph_builder.h"
#include "algo/services/feature_services.h"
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
                        algo::KeyMatchSelector &key_match_selector,
                        algo::FeatureServices &feature_services,
                        algo::SceneGraphBuilder &scene_graph_builder,
                        algo::SceneGraphFactory &graph_factory);

        void Subscribe(asio::any_io_executor executor, std::function<void(SlamSnapshot &&)> on_snapshot);
        void Run();

    private:
        bool Track(const algo::FrameData &frame_data);

        services::IFrameProvider &frame_provider_;
        algo::IFrameProcessor &frame_processor_;
        algo::KeyMatchSelector &key_match_selector_;
        algo::FeatureServices &feature_services_;
        algo::SceneGraphBuilder &scene_graph_builder_;
        algo::SceneGraphFactory &graph_factory_;
        std::unique_ptr<algo::SceneGraph> graph_;
        SlamState state_ = SlamState::kRunning;
        core::Observable<SlamSnapshot> snapshots_;
    };
}
