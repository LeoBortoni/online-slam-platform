#pragma once

#include <cstddef>

#include <opencv2/core.hpp>
#include <rerun.hpp>

#include "visualizer/scene.h"

namespace visualizer
{
    class RerunRenderer
    {
    public:
        explicit RerunRenderer(const CameraIntrinsics &intrinsics);

        void SetFrame(size_t frame_id);
        void DrawNewestNode(const Cameras &cameras, const Points &points);
        void DrawStatus(const Status &status, size_t frame_id);
        void DrawImage(const cv::Mat &image);

    private:
        void DrawPoints(size_t node_id, const Points &points);
        void DrawTrajectory(const Cameras &cameras);
        void DrawCamera(const Camera &camera, float frustum_depth);
        void DrawStats(size_t cameras, size_t latest_points);

        rerun::RecordingStream recording_;
    };
}
