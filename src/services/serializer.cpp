#include "services/serializer.h"

#include <fstream>
#include <span>
#include <map>
#include <ranges>

#include <Eigen/Dense>
#include <nlohmann/json.hpp>

#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/core.h"

namespace services
{
    void SerializeGraph(const algo::SceneGraph *graph, const std::string &output_filepath)
    {
        nlohmann::json json_payload;
        auto nodes_array = nlohmann::json::array();

        auto nodes = graph->GetAllNodes();

        for (size_t i = 0; i < nodes.size(); ++i)
        {
            auto node = nodes[i];
            nlohmann::json node_json;

            node_json["frame_id"] = node->Id();
            node_json["num_observations"] = node->GetObservations().size();

            Eigen::Matrix3d R_wc = node->camera_pose.R.transpose();
            Eigen::Vector3d C_w = -R_wc * node->camera_pose.T;

            auto r_array = nlohmann::json::array();
            auto c_array = nlohmann::json::array();

            for (int r = 0; r < 3; ++r)
            {
                for (int c = 0; c < 3; ++c)
                {
                    r_array.push_back(R_wc(r, c));
                }
            }

            for (int r = 0; r < 3; ++r)
            {
                c_array.push_back(C_w(r));
            }

            node_json["R_wc"] = r_array;
            node_json["C_w"] = c_array;

            auto edges_array = nlohmann::json::array();
            for (auto it = node->covisible_nodes.begin(); it != node->covisible_nodes.end(); ++it)
            {
                nlohmann::json edge_json;
                edge_json["target_node"] = it->second.target_node;
                edge_json["weight"] = it->second.shared_tracks_count;
                edges_array.push_back(edge_json);
            }

            node_json["covisibility_edges"] = edges_array;
            nodes_array.push_back(node_json);
        }

        json_payload["nodes"] = nodes_array;

        std::ofstream out_file(output_filepath);
        if (out_file.is_open())
        {
            out_file << json_payload.dump(4);
            out_file.close();
        }
    }

    void SerializeDetectedFeatures(const std::vector<algo::FrameData> &frame_datas, const std::string &output_filepath)
    {
        auto j_out = nlohmann::json::array();

        for (const auto &fd : frame_datas)
        {
            auto j_frame = nlohmann::json::object();
            j_frame["frame_id"] = fd.id;

            auto j_keypoints = nlohmann::json::array();
            for (const auto &pt : fd.frame_features.feature_pts)
            {
                auto j_pt = nlohmann::json::object();
                j_pt["x"] = pt.x;
                j_pt["y"] = pt.y;
                j_keypoints.push_back(std::move(j_pt));
            }

            j_frame["keypoints"] = std::move(j_keypoints);
            j_out.push_back(std::move(j_frame));
        }

        auto f = std::ofstream(output_filepath);
        f << j_out.dump(1);
    }

    void SerializeMatchedFeatures(const std::vector<algo::FrameData> &frame_datas, const std::vector<algo::FrameMatch> &matches, const std::string &output_filepath)
    {
        auto j_out = nlohmann::json::array();

        for (const auto &match : matches)
        {
            auto it_query = std::ranges::find(frame_datas, match.query_frame, &algo::FrameData::id);
            auto it_train = std::ranges::find(frame_datas, match.train_frame, &algo::FrameData::id);

            if (it_query == frame_datas.end() || it_train == frame_datas.end())
            {
                continue;
            }

            auto fd_query = *it_query;
            auto fd_train = *it_train;

            auto j_match_set = nlohmann::json::object();
            j_match_set["query_frame"] = match.query_frame;
            j_match_set["train_frame"] = match.train_frame;

            auto j_matches = nlohmann::json::array();

            for (const auto &fm : match.features_match)
            {
                auto pt_query = fd_query.frame_features.feature_pts[fm.feature_query_idx];
                auto pt_train = fd_train.frame_features.feature_pts[fm.feature_train_idx];

                auto j_query = nlohmann::json::object();
                j_query["x"] = pt_query.x;
                j_query["y"] = pt_query.y;

                auto j_train = nlohmann::json::object();
                j_train["x"] = pt_train.x;
                j_train["y"] = pt_train.y;

                auto j_m = nlohmann::json::object();
                j_m["distance"] = fm.distance;
                j_m["query"] = std::move(j_query);
                j_m["train"] = std::move(j_train);

                j_matches.push_back(std::move(j_m));
            }

            j_match_set["matches"] = std::move(j_matches);
            j_out.push_back(std::move(j_match_set));
        }

        auto f = std::ofstream(output_filepath);
        f << j_out.dump(1);
    }
}