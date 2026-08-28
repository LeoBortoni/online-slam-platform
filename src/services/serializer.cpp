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
#include "algo/frames_observation.h"

namespace services
{
    namespace
    {
        template <typename Derived>
        nlohmann::json SerializeEigenMatrix(const Eigen::MatrixBase<Derived> &mat)
        {
            auto root = nlohmann::json::array();
            for (auto r = 0; r < mat.rows(); ++r)
            {
                auto row = nlohmann::json::array();
                for (auto c = 0; c < mat.cols(); ++c)
                {
                    row.push_back(mat(r, c));
                }
                root.push_back(std::move(row));
            }
            return root;
        }
    }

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

    void SerializeFramesObservationMatches(const std::vector<algo::FramesObsevationMatches> &fobs, const std::string &filepath)
    {
        nlohmann::json root = nlohmann::json::array();

        for (size_t i = 0; i < fobs.size(); ++i)
        {
            const algo::FramesObsevationMatches &obs = fobs[i];
            nlohmann::json j_obs;

            j_obs["frame1_id"] = obs.frame1_id;
            j_obs["frame2_id"] = obs.frame2_id;
            j_obs["pts2d_1"] = SerializeEigenMatrix(obs.pts2d_1);
            j_obs["pts2d_2"] = SerializeEigenMatrix(obs.pts2d_2);

            root.push_back(j_obs);
        }

        std::ofstream ofs(filepath);
        ofs << root.dump(0);
    }

}