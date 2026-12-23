#pragma once

#include <optional>

#include "model/slam_snapshot.h"
#include "visualizer/rerun_renderer.h"
#include "visualizer/scene.h"

namespace visualizer
{
    class OnlineSlamVisualizer
    {
    public:
        explicit OnlineSlamVisualizer(const CameraIntrinsics &intrinsics);

        void Show(const model::SlamSnapshot &snapshot);

    private:
        RerunRenderer renderer_;
        Cameras cameras_;
        std::optional<Status> shown_status_;
    };
}
