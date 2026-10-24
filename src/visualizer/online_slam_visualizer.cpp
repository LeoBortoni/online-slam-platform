#include "visualizer/online_slam_visualizer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <fmt/format.h>
#include <glog/logging.h>
#include <opencv2/imgcodecs.hpp>

namespace visualizer
{
    namespace
    {
        rerun::Position3D ToPosition(const Eigen::Vector3d &point)
        {
            return {static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z())};
        }

        Eigen::Vector3d CameraCenter(const algo::CameraPose &pose)
        {
            return -pose.R.transpose() * pose.T;
        }

        struct MapPoint
        {
            Eigen::Vector3d position;
            bool tracked;
        };

        double Quantile(std::vector<double> values, double quantile)
        {
            auto position = values.begin() + static_cast<std::ptrdiff_t>(quantile * static_cast<double>(values.size() - 1));
            std::nth_element(values.begin(), position, values.end());
            return *position;
        }

        std::vector<MapPoint> WithoutFarOutliers(const std::vector<MapPoint> &points)
        {
            if (points.empty())
            {
                return points;
            }

            Eigen::Vector3d median;

            for (Eigen::Index axis = 0; axis < 3; ++axis)
            {
                std::vector<double> coordinates;
                coordinates.reserve(points.size());

                for (const MapPoint &point : points)
                {
                    coordinates.push_back(point.position[axis]);
                }

                median[axis] = Quantile(std::move(coordinates), 0.5);
            }

            std::vector<double> distances;
            distances.reserve(points.size());

            for (const MapPoint &point : points)
            {
                distances.push_back((point.position - median).norm());
            }

            constexpr double kTypicalDistanceQuantile = 0.9;
            constexpr double kFarOutlierFactor = 3.0;
            const double max_distance = kFarOutlierFactor * Quantile(distances, kTypicalDistanceQuantile);

            std::vector<MapPoint> near_points;
            near_points.reserve(points.size());

            for (const MapPoint &point : points)
            {
                if ((point.position - median).norm() <= max_distance)
                {
                    near_points.push_back(point);
                }
            }

            return near_points;
        }

        std::array<float, 9> ColumnMajor(const Eigen::Matrix3d &matrix)
        {
            std::array<float, 9> columns;

            for (Eigen::Index col = 0; col < 3; ++col)
            {
                for (Eigen::Index row = 0; row < 3; ++row)
                {
                    columns[col * 3 + row] = static_cast<float>(matrix(row, col));
                }
            }

            return columns;
        }
    }

    OnlineSlamVisualizer::OnlineSlamVisualizer(const algo::Intrinsics &intrinsics)
        : recording_("online_slam")
    {
        rerun::Error spawn_result = recording_.spawn();

        if (spawn_result.is_err())
        {
            LOG(ERROR) << fmt::format("Failed to spawn the Rerun viewer: {}", spawn_result.description);
        }

        recording_.log_static("world", rerun::ViewCoordinates::RDF);

        recording_.log_static("world/camera",
                              rerun::Pinhole(ColumnMajor(intrinsics.K))
                                  .with_resolution(static_cast<float>(intrinsics.width), static_cast<float>(intrinsics.height)));
    }

    void OnlineSlamVisualizer::Show(const model::SlamSnapshot &snapshot)
    {
        recording_.set_time_sequence("frame", static_cast<int64_t>(snapshot.frame.id));

        if (snapshot.graph.poses.size() != shown_node_count_)
        {
            ShowGraph(snapshot.graph);
            shown_node_count_ = snapshot.graph.poses.size();
        }

        if (snapshot.state != shown_state_)
        {
            ShowState(snapshot.state, snapshot.frame.id);
            shown_state_ = snapshot.state;
        }

        ShowImage(snapshot.frame.image);
    }

    void OnlineSlamVisualizer::ShowGraph(const model::GraphSnapshot &graph)
    {
        if (graph.poses.empty())
        {
            return;
        }

        const auto &[newest_node, newest_pose] = *graph.poses.rbegin();

        std::vector<MapPoint> points;
        points.reserve(graph.tracks.size());

        for (const auto &[track_id, track] : graph.tracks)
        {
            const bool tracked = std::ranges::any_of(track.observations, [newest_node](const model::ObservationSnapshot &observation)
                                                     { return observation.node_id == newest_node; });

            points.push_back(MapPoint{.position = track.pt3d, .tracked = tracked});
        }

        std::vector<rerun::Position3D> map_points;
        std::vector<rerun::Position3D> tracked_points;
        map_points.reserve(points.size());

        for (const MapPoint &point : WithoutFarOutliers(points))
        {
            (point.tracked ? tracked_points : map_points).push_back(ToPosition(point.position));
        }

        std::vector<rerun::Position3D> camera_centers;
        camera_centers.reserve(graph.poses.size());
        Eigen::AlignedBox3d trajectory_box;

        for (const auto &[node_id, pose] : graph.poses)
        {
            const Eigen::Vector3d center = CameraCenter(pose);
            camera_centers.push_back(ToPosition(center));
            trajectory_box.extend(center);
        }

        recording_.log("world/map/points",
                       rerun::Points3D(map_points)
                           .with_radii(rerun::Radius::ui_points(1.5f))
                           .with_colors(rerun::Color(150, 150, 160)));

        recording_.log("world/map/tracked",
                       rerun::Points3D(tracked_points)
                           .with_radii(rerun::Radius::ui_points(3.0f))
                           .with_colors(rerun::Color(255, 140, 0)));

        recording_.log("world/trajectory",
                       rerun::LineStrips3D(rerun::LineStrip3D(camera_centers))
                           .with_radii(rerun::Radius::ui_points(2.5f))
                           .with_colors(rerun::Color(0, 220, 120)));

        recording_.log("world/keyframes",
                       rerun::Points3D(camera_centers)
                           .with_radii(rerun::Radius::ui_points(5.0f))
                           .with_colors(rerun::Color(0, 170, 255)));

        const Eigen::Vector3d center = CameraCenter(newest_pose);
        recording_.log("world/camera",
                       rerun::Transform3D()
                           .with_translation(std::array<float, 3>{static_cast<float>(center.x()),
                                                                  static_cast<float>(center.y()),
                                                                  static_cast<float>(center.z())})
                           .with_mat3x3(ColumnMajor(newest_pose.R.transpose())));

        constexpr double kFrustumShareOfTrajectory = 0.1;
        recording_.log("world/camera",
                       rerun::Pinhole::update_fields().with_image_plane_distance(
                           static_cast<float>(kFrustumShareOfTrajectory * trajectory_box.diagonal().norm())));

        recording_.log("stats/keyframes", rerun::Scalars(static_cast<double>(graph.poses.size())));
        recording_.log("stats/tracked_points", rerun::Scalars(static_cast<double>(tracked_points.size())));
    }

    void OnlineSlamVisualizer::ShowState(model::SlamState state, algo::FrameID frame_id)
    {
        if (state == model::SlamState::kLost)
        {
            recording_.log("status", rerun::TextLog(fmt::format("Tracking lost at frame {}", frame_id))
                                         .with_level(rerun::TextLogLevel::Warning));
            return;
        }

        recording_.log("status", rerun::TextLog(fmt::format("Tracking from frame {}", frame_id))
                                     .with_level(rerun::TextLogLevel::Info));
    }

    void OnlineSlamVisualizer::ShowImage(const cv::Mat &image)
    {
        std::vector<uint8_t> jpeg;
        cv::imencode(".jpg", image, jpeg);

        recording_.log("world/camera/image",
                       rerun::EncodedImage::from_bytes(std::move(jpeg), rerun::components::MediaType::jpeg()));
    }
}
