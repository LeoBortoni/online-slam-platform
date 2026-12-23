#include "visualizer/rerun_renderer.h"

#include <cstdint>
#include <ranges>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <fmt/format.h>
#include <glog/logging.h>
#include <opencv2/imgcodecs.hpp>

#include "visualizer/outlier_filter.h"

namespace visualizer
{
    namespace
    {
        rerun::Position3D ToPosition(const Eigen::Vector3f &point)
        {
            return {point.x(), point.y(), point.z()};
        }

        // Rerun and Eigen both store matrices column by column.
        rerun::datatypes::Mat3x3 ToMat3x3(const Eigen::Matrix3f &matrix)
        {
            return rerun::datatypes::Mat3x3(matrix.data());
        }

        std::vector<rerun::Position3D> VisiblePositions(const Points &points)
        {
            return WithoutFarOutliers(points) |
                   std::views::transform(ToPosition) |
                   std::ranges::to<std::vector>();
        }

        float FrustumDepth(const Cameras &cameras)
        {
            Eigen::AlignedBox3f trajectory_box;

            for (const Camera &camera : cameras | std::views::values)
            {
                trajectory_box.extend(camera.center);
            }

            constexpr float kShareOfTrajectory = 0.1f;
            return kShareOfTrajectory * trajectory_box.diagonal().norm();
        }
    }

    RerunRenderer::RerunRenderer(const CameraIntrinsics &intrinsics)
        : recording_("online_slam")
    {
        rerun::Error spawn_result = recording_.spawn();

        if (spawn_result.is_err())
        {
            LOG(ERROR) << fmt::format("Failed to spawn the Rerun viewer: {}", spawn_result.description);
        }

        recording_.log_static("world", rerun::ViewCoordinates::RDF);

        recording_.log_static("world/camera",
                              rerun::Pinhole(ToMat3x3(intrinsics.matrix)).with_resolution(intrinsics.width, intrinsics.height));

        // The viewer sets up its 3D view with the first data it gets, so the lines above must arrive before any point.
        if (rerun::Error flush_result = recording_.flush_blocking(); flush_result.is_err())
        {
            LOG(ERROR) << fmt::format("Failed to send the setup to the Rerun viewer: {}", flush_result.description);
        }
    }

    void RerunRenderer::SetFrame(size_t frame_id)
    {
        recording_.set_time_sequence("frame", static_cast<int64_t>(frame_id));
    }

    void RerunRenderer::DrawNewestNode(const Cameras &cameras, const Points &points)
    {
        const auto &[node_id, camera] = *cameras.rbegin();

        DrawPoints(node_id, points);
        DrawTrajectory(cameras);
        DrawCamera(camera, FrustumDepth(cameras));
        DrawStats(cameras.size(), points.size());
    }

    void RerunRenderer::DrawPoints(size_t node_id, const Points &points)
    {
        const std::vector<rerun::Position3D> positions = VisiblePositions(points);

        recording_.log(fmt::format("world/map/points/{}", node_id),
                       rerun::Points3D(positions)
                           .with_radii(rerun::Radius::ui_points(1.5f))
                           .with_colors(rerun::Color(150, 150, 160)));

        recording_.log("world/map/tracked",
                       rerun::Points3D(positions)
                           .with_radii(rerun::Radius::ui_points(3.0f))
                           .with_colors(rerun::Color(255, 140, 0)));
    }

    void RerunRenderer::DrawTrajectory(const Cameras &cameras)
    {
        std::vector<rerun::Position3D> centers;
        centers.reserve(cameras.size());

        for (const Camera &camera : cameras | std::views::values)
        {
            centers.push_back(ToPosition(camera.center));
        }

        recording_.log("world/trajectory",
                       rerun::LineStrips3D(rerun::LineStrip3D(centers))
                           .with_radii(rerun::Radius::ui_points(2.5f))
                           .with_colors(rerun::Color(0, 220, 120)));

        recording_.log("world/keyframes",
                       rerun::Points3D(std::move(centers))
                           .with_radii(rerun::Radius::ui_points(5.0f))
                           .with_colors(rerun::Color(0, 170, 255)));
    }

    void RerunRenderer::DrawCamera(const Camera &camera, float frustum_depth)
    {
        recording_.log("world/camera",
                       rerun::Transform3D()
                           .with_translation(rerun::components::Translation3D(camera.center.data()))
                           .with_mat3x3(ToMat3x3(camera.axes)));

        recording_.log("world/camera", rerun::Pinhole::update_fields().with_image_plane_distance(frustum_depth));
    }

    void RerunRenderer::DrawStats(size_t cameras, size_t latest_points)
    {
        recording_.log("stats/keyframes", rerun::Scalars(static_cast<double>(cameras)));
        recording_.log("stats/tracked_points", rerun::Scalars(static_cast<double>(latest_points)));
    }

    void RerunRenderer::DrawStatus(const Status &status, size_t frame_id)
    {
        recording_.log("status", rerun::TextLog(fmt::format("State: {} (from frame {})", status.name, frame_id))
                                     .with_level(status.is_warning ? rerun::TextLogLevel::Warning : rerun::TextLogLevel::Info));
    }

    void RerunRenderer::DrawImage(const cv::Mat &image)
    {
        std::vector<uint8_t> jpeg;
        cv::imencode(".jpg", image, jpeg);

        recording_.log("world/camera/image",
                       rerun::EncodedImage::from_bytes(std::move(jpeg), rerun::components::MediaType::jpeg()));
    }
}
