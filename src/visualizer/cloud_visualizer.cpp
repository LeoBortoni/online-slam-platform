#include "cloud_visualizer.h"

#include <vector>
#include <iostream>
#include <string>
#include <array>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <rerun.hpp>

#include "algo/core.h"
#include "algo/tracker.h"

namespace visualizer
{
    void PlotReconstruction(const algo::ReconstructionMap &recon_map, const algo::Intrinsics &intrinsics)
    {
        rerun::RecordingStream rec("SfM_Reconstruction");

        auto spawn_result = rec.spawn();
        if (spawn_result.is_err())
        {
            std::cout << "Failed to spawn Rerun viewer: " << spawn_result.description << std::endl;
            return;
        }

        rec.log("reconstruction", rerun::ViewCoordinates::RDF);

        std::vector<rerun::Position3D> point_cloud;
        point_cloud.reserve(recon_map.GetAllTracks().size());

        for (const auto &[tid, track] : recon_map.GetAllTracks())
        {
            point_cloud.push_back({static_cast<float>(track.pt_3d.x),
                                   static_cast<float>(track.pt_3d.y),
                                   static_cast<float>(track.pt_3d.z)});
        }

        std::vector<rerun::Radius> pt_radii = {rerun::Radius::ui_points(2.0f)};
        std::vector<rerun::Color> pt_colors = {rerun::Color(200, 200, 200)};

        rec.log("reconstruction/points",
                rerun::Points3D(point_cloud)
                    .with_radii(pt_radii)
                    .with_colors(pt_colors));

        std::vector<rerun::Position3D> camera_centers;
        camera_centers.reserve(recon_map.GetAllPoses().size());

        for (const auto &[fid, pose] : recon_map.GetAllPoses())
        {
            // C = -R^T * T
            Eigen::Vector3d C = -pose.R.transpose() * pose.T;

            camera_centers.push_back({static_cast<float>(C.x()),
                                      static_cast<float>(C.y()),
                                      static_cast<float>(C.z())});
        }

        std::vector<rerun::Radius> path_radii = {rerun::Radius::ui_points(3.0f)};
        std::vector<rerun::Color> path_colors = {rerun::Color(0, 255, 0)};
        rerun::LineStrip3D camera_strip(camera_centers);

        rec.log("reconstruction/camera_path",
                rerun::LineStrips3D(camera_strip)
                    .with_radii(path_radii)
                    .with_colors(path_colors));

        std::vector<rerun::Radius> node_radii = {rerun::Radius::ui_points(6.0f)};
        std::vector<rerun::Color> node_colors = {rerun::Color(255, 0, 0)};

        rec.log("reconstruction/camera_nodes",
                rerun::Points3D(camera_centers)
                    .with_radii(node_radii)
                    .with_colors(node_colors));

        for (const auto &[fid, pose] : recon_map.GetAllPoses())
        {
            rec.set_time_sequence("frame", fid);

            // C = -R^T * T
            Eigen::Vector3d C = -pose.R.transpose() * pose.T;
            Eigen::Matrix3d R_t = pose.R.transpose();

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

            rec.log(cam_path, rerun::Transform3D()
                                  .with_translation(c_vec)
                                  .with_mat3x3(r_col_major));

            rec.log(cam_path, rerun::Pinhole(k_col_major)
                                  .with_resolution({static_cast<float>(intrinsics.width), static_cast<float>(intrinsics.height)})
                                  .with_image_plane_distance(0.5f));
        }
    }
}