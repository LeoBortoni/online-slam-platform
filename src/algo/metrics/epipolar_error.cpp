#include "epipolar_error.h"

#include <cmath>
#include <numeric>
#include <algorithm>
#include <ranges>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Dense>

#include "algo/core.h"
namespace algo
{
    double ComputeEpipolarError(const CameraPose &relative_pose, const Eigen::Matrix3d &K, const Eigen::Vector2d &pt1, const Eigen::Vector2d &pt2)
    {
        Eigen::Vector3d t = relative_pose.T;
        Eigen::Matrix3d R = relative_pose.R;

        Eigen::Matrix3d t_x;
        t_x << 0.0, -t.z(), t.y(),
            t.z(), 0.0, -t.x(),
            -t.y(), t.x(), 0.0;

        Eigen::Matrix3d E = t_x * R;

        Eigen::Matrix3d K_inv = K.inverse();
        Eigen::Matrix3d F = K_inv.transpose() * E * K_inv;

        Eigen::Vector3d p1(pt1.x(), pt1.y(), 1.0);
        Eigen::Vector3d p2(pt2.x(), pt2.y(), 1.0);

        Eigen::Vector3d l2 = F * p1;
        Eigen::Vector3d l1 = F.transpose() * p2;

        double d2_den = l2.head<2>().norm();
        double d2 = (d2_den > 1e-8) ? (std::abs(p2.dot(l2)) / d2_den) : 0.0;

        double d1_den = l1.head<2>().norm();
        double d1 = (d1_den > 1e-8) ? (std::abs(p1.dot(l1)) / d1_den) : 0.0;

        return (d1 + d2) / 2.0;
    }

    MatchesEpipolarError EvaluateMatches(const std::vector<algo::FrameMatch> &matches, const std::vector<algo::FrameData> &frame_data, const std::vector<std::pair<algo::FrameID, algo::CameraPose>> &camera_path, const Eigen::Matrix3d &K)
    {
        std::vector<double> errors;

        for (const auto &match : matches)
        {
            auto it_q = std::ranges::find(camera_path, match.query_frame, &std::pair<FrameID, CameraPose>::first);
            auto it_t = std::ranges::find(camera_path, match.train_frame, &std::pair<FrameID, CameraPose>::first);

            auto fd_q_it = std::ranges::find(frame_data, match.query_frame, &algo::FrameData::id);
            auto fd_t_it = std::ranges::find(frame_data, match.train_frame, &algo::FrameData::id);

            if (it_q == camera_path.end() || it_t == camera_path.end() || fd_q_it == frame_data.end() || fd_t_it == frame_data.end())
            {
                continue;
            }

            CameraPose pose_q = it_q->second;
            CameraPose pose_t = it_t->second;

            CameraPose rel_pose;
            rel_pose.R = pose_t.R * pose_q.R.transpose();
            rel_pose.T = pose_t.T - rel_pose.R * pose_q.T;

            for (const auto &fm : match.features_match)
            {
                algo::FeaturePoint pt1_raw = fd_q_it->frame_features.feature_pts[fm.feature_query_idx];
                algo::FeaturePoint pt2_raw = fd_t_it->frame_features.feature_pts[fm.feature_train_idx];

                Eigen::Vector2d pt1(pt1_raw.x, pt1_raw.y);
                Eigen::Vector2d pt2(pt2_raw.x, pt2_raw.y);

                double err = ComputeEpipolarError(rel_pose, K, pt1, pt2);
                errors.push_back(err);
            }
        }

        if (errors.empty())
        {
            return MatchesEpipolarError{0.0, 0.0, 0.0, 0.0};
        }

        double sum = std::accumulate(errors.begin(), errors.end(), 0.0);
        double mean = sum / static_cast<double>(errors.size());

        double sq_sum = std::inner_product(errors.begin(), errors.end(), errors.begin(), 0.0);
        double std_dev = std::sqrt(sq_sum / static_cast<double>(errors.size()) - mean * mean);

        auto max_it = std::ranges::max_element(errors);
        double max_val = *max_it;

        std::ranges::sort(errors);
        size_t mid = errors.size() / 2;
        double median = errors.size() % 2 == 0 ? (errors[mid - 1] + errors[mid]) / 2.0 : errors[mid];

        return MatchesEpipolarError{mean, std_dev, max_val, median};
    }
}