#include "model/online_slam_model.h"

#include <optional>
#include <utility>

#include <fmt/format.h>
#include <glog/logging.h>

#include "algo/frames_observation.h"
#include "model/graph_snapshotter.h"

namespace model
{
    OnlineSlamModel::OnlineSlamModel(services::IFrameProvider &frame_provider,
                                     algo::IFrameProcessor &frame_processor,
                                     algo::KeyMatchSelector &key_match_selector,
                                     algo::SceneGraphBuilder &scene_graph_builder)
        : frame_provider_(frame_provider),
          frame_processor_(frame_processor),
          key_match_selector_(key_match_selector),
          scene_graph_builder_(scene_graph_builder)
    {
    }

    void OnlineSlamModel::Subscribe(asio::any_io_executor executor, std::function<void(SlamSnapshot &&)> on_snapshot)
    {
        snapshots_.Subscribe(std::move(executor), std::move(on_snapshot));
    }

    void OnlineSlamModel::Run()
    {
        GraphSnapshot graph_snapshot;

        while (std::optional<services::Frame> frame = frame_provider_.Next())
        {
            algo::ProcessedFrame processed = frame_processor_.ProcessFrame(frame->image, frame->id);

            if (state_ == SlamState::kRunning && processed.frame_data && Track(*processed.frame_data))
            {
                graph_snapshot = TakeGraphSnapshot(world_);
            }

            snapshots_.Publish(SlamSnapshot{.frame = services::Frame{.id = frame->id, .image = std::move(processed.image)},
                                            .state = state_,
                                            .graph = graph_snapshot});
        }

        LOG(INFO) << fmt::format("Online SLAM finished with {} nodes", world_.AllNodes().size());
    }

    bool OnlineSlamModel::Track(const algo::FrameData &frame_data)
    {
        const bool initializing = world_.Empty();
        std::optional<algo::FrameMatch> keyframe = key_match_selector_.Append(frame_data);

        if (!reference_features_)
        {
            reference_features_ = frame_data.frame_features;
        }

        if (!keyframe)
        {
            return false;
        }

        const algo::FramesObsevationMatches match =
            algo::ToFramesObservationMatches(*keyframe, *reference_features_, frame_data.frame_features);
        reference_features_ = frame_data.frame_features;

        if (scene_graph_builder_.Add(world_, match))
        {
            return true;
        }

        if (!initializing)
        {
            state_ = SlamState::kLost;
            LOG(INFO) << fmt::format("Online SLAM lost at frame {}: keyframe {} -> {} could not extend the graph",
                                     frame_data.id, keyframe->frame1, keyframe->frame2);
        }

        return false;
    }
}
