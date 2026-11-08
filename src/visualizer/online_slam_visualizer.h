#pragma once

#include <optional>

#include <opencv2/core.hpp>
#include <rerun.hpp>

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "model/graph_snapshot.h"
#include "model/slam_snapshot.h"
#include "model/slam_state.h"

namespace visualizer
{
    class OnlineSlamVisualizer
    {
    public:
        explicit OnlineSlamVisualizer(const algo::Intrinsics &intrinsics);

        void Show(const model::SlamSnapshot &snapshot);

    private:
        void ShowGraph(const model::GraphSnapshot &graph);
        void ShowState(model::SlamState state, algo::FrameID frame_id);
        void ShowImage(const cv::Mat &image);

        rerun::RecordingStream recording_;
        size_t shown_node_count_ = 0;
        std::optional<model::SlamState> shown_state_;
    };
}
