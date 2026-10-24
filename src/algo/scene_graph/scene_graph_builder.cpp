#include "algo/scene_graph/scene_graph_builder.h"

#include <optional>
#include <vector>

namespace algo
{
    SceneGraphBuilder::SceneGraphBuilder(const Intrinsics &intrinsics,
                                         FirstNodeComputer &first_node_computer,
                                         GraphSequencer &graph_sequencer)
        : intrinsics_(intrinsics),
          first_node_computer_(first_node_computer),
          graph_sequencer_(graph_sequencer)
    {
    }

    bool SceneGraphBuilder::Add(SceneGraph &graph, const FramesObsevationMatches &match)
    {
        if (!graph.GetAllNodes().empty())
        {
            return graph_sequencer_.Extend(graph, match);
        }

        std::optional<FirstNodeComputer::InitialNodes> initial_nodes = first_node_computer_.ComputeNodes(intrinsics_, match);

        if (!initial_nodes)
        {
            return false;
        }

        graph.AddNode(initial_nodes->node1);
        graph.AddNode(initial_nodes->node2);

        std::vector<CovisibilityEdge> covisibility_edges = ComputeEdges(graph, initial_nodes->node2);
        graph.AddCovisibilityEdges(initial_nodes->node2.Id(), covisibility_edges);

        return true;
    }
}
