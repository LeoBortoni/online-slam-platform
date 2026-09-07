#include "cloud_visualizer.h"

#include <vector>
#include <string>
#include <array>
#include <memory>
#include <optional>
#include <utility>

#include <glog/logging.h>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <rerun.hpp>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/services/track_services.h"

namespace visualizer
{
    void PlotReconstruction(const algo::SceneGraph *graph, const algo::TrackServices *track_services, const algo::Intrinsics &intrinsics, rerun::RecordingStream *rec_ptr)
    {
        rerun::RecordingStream *rec = rec_ptr == nullptr ? new rerun::RecordingStream("Reconstruction") : rec_ptr;
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (rec_ptr == nullptr)
        {
            rerun::Error spawn_result = rec->spawn();
            if (spawn_result.is_err())
            {
                LOG(INFO) << "Failed to spawn Rerun viewer: " << spawn_result.description;
                return;
            }
        }

        rec->log("reconstruction", rerun::ViewCoordinates::RDF);

        std::vector<rerun::Position3D> axis_origins = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
        std::vector<rerun::Vector3D> axis_vectors = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
        std::vector<rerun::Color> axis_colors = {rerun::Color(255, 0, 0), rerun::Color(0, 255, 0), rerun::Color(0, 0, 255)};

        rec->log("reconstruction/reference_system",
                 rerun::Arrows3D::from_vectors(axis_vectors)
                     .with_origins(axis_origins)
                     .with_colors(axis_colors));

        std::vector<rerun::Position3D> point_cloud;
        point_cloud.reserve(track_services->GetAllTracks().size());

        for (const algo::Track *const track_ptr : track_services->GetAllTracks())
        {
            point_cloud.push_back({static_cast<float>(track_ptr->pt3d.x()),
                                   static_cast<float>(track_ptr->pt3d.y()),
                                   static_cast<float>(track_ptr->pt3d.z())});
        }

        std::vector<rerun::Radius> pt_radii = {rerun::Radius::ui_points(2.0f)};
        std::vector<rerun::Color> pt_colors = {rerun::Color(200, 200, 200)};

        rec->log("reconstruction/points",
                 rerun::Points3D(point_cloud)
                     .with_radii(pt_radii)
                     .with_colors(pt_colors));

        std::vector<rerun::Position3D> camera_centers;
        camera_centers.reserve(graph->GetAllNodes().size());

        for (const algo::SceneNode *const node_ptr : graph->GetAllNodes())
        {
            Eigen::Vector3d C = -node_ptr->camera_pose.R.transpose() * node_ptr->camera_pose.T;

            camera_centers.push_back({static_cast<float>(C.x()),
                                      static_cast<float>(C.y()),
                                      static_cast<float>(C.z())});
        }

        std::vector<rerun::Radius> path_radii = {rerun::Radius::ui_points(3.0f)};
        std::vector<rerun::Color> path_colors = {rerun::Color(0, 255, 0)};
        rerun::LineStrip3D camera_strip(camera_centers);

        rec->log("reconstruction/camera_path",
                 rerun::LineStrips3D(camera_strip)
                     .with_radii(path_radii)
                     .with_colors(path_colors));

        std::vector<rerun::Radius> node_radii = {rerun::Radius::ui_points(6.0f)};
        std::vector<rerun::Color> node_colors = {rerun::Color(255, 0, 0)};

        rec->log("reconstruction/camera_nodes",
                 rerun::Points3D(camera_centers)
                     .with_radii(node_radii)
                     .with_colors(node_colors));

        for (const algo::SceneNode *const node_ptr : graph->GetAllNodes())
        {
            rec->set_time_sequence("frame", node_ptr->Id());

            Eigen::Vector3d C = -node_ptr->camera_pose.R.transpose() * node_ptr->camera_pose.T;
            Eigen::Matrix3d R_t = node_ptr->camera_pose.R.transpose();

            std::array<float, 3> c_vec = {
                static_cast<float>(C.x()),
                static_cast<float>(C.y()),
                static_cast<float>(C.z())};

            std::array<float, 9> r_col_major = {
                static_cast<float>(R_t(0, 0)), static_cast<float>(R_t(1, 0)), static_cast<float>(R_t(2, 0)),
                static_cast<float>(R_t(0, 1)), static_cast<float>(R_t(1, 1)), static_cast<float>(R_t(2, 1)),
                static_cast<float>(R_t(0, 2)), static_cast<float>(R_t(1, 2)), static_cast<float>(R_t(2, 2))};

            std::array<float, 9> k_col_major = {
                static_cast<float>(intrinsics.K(0, 0)), static_cast<float>(intrinsics.K(1, 0)), static_cast<float>(intrinsics.K(2, 0)),
                static_cast<float>(intrinsics.K(0, 1)), static_cast<float>(intrinsics.K(1, 1)), static_cast<float>(intrinsics.K(2, 1)),
                static_cast<float>(intrinsics.K(0, 2)), static_cast<float>(intrinsics.K(1, 2)), static_cast<float>(intrinsics.K(2, 2))};

            std::string cam_path = "reconstruction/intrinsics";

            rec->log(cam_path, rerun::Transform3D()
                                   .with_translation(c_vec)
                                   .with_mat3x3(r_col_major));

            rec->log(cam_path, rerun::Pinhole(k_col_major)
                                   .with_resolution({static_cast<float>(intrinsics.width), static_cast<float>(intrinsics.height)})
                                   .with_image_plane_distance(0.5f));
        }
    }
}