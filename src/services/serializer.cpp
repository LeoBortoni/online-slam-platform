#include "services/serializer.h"

#include <fstream>
#include <span>
#include <map>

#include <nlohmann/json.hpp>

#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"

namespace services
{
    void SerializeGraph(const algo::SceneGraph *graph, const std::string &output_filepath)
    {
        nlohmann::json json_payload;
        nlohmann::json nodes_array = nlohmann::json::array();

        std::span<const algo::SceneNode *const> nodes = graph->GetAllNodes();

        for (size_t i = 0; i < nodes.size(); ++i)
        {
            const algo::SceneNode *node = nodes[i];
            nlohmann::json node_json;

            node_json["frame_id"] = node->Id();
            node_json["num_observations"] = node->GetObservations().size();

            nlohmann::json r_array = nlohmann::json::array();
            nlohmann::json t_array = nlohmann::json::array();

            for (int r = 0; r < 3; ++r)
            {
                for (int c = 0; c < 3; ++c)
                {
                    r_array.push_back(node->camera_pose.R(r, c));
                }
            }

            for (int r = 0; r < 3; ++r)
            {
                t_array.push_back(node->camera_pose.T(r));
            }

            node_json["R_cw"] = r_array;
            node_json["t_cw"] = t_array;

            nlohmann::json edges_array = nlohmann::json::array();
            for (std::map<algo::FrameID, algo::CovisibilityEdge>::const_iterator it = node->covisible_nodes.begin(); it != node->covisible_nodes.end(); ++it)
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
}