#include "model/graph_snapshotter.h"

namespace model
{
    GraphSnapshot TakeGraphSnapshot(const algo::SceneGraph &graph)
    {
        GraphSnapshot snapshot;

        for (const algo::Track *const track : graph.GetAllTracks())
        {
            snapshot.tracks[track->id].pt3d = track->pt3d;
        }

        for (const algo::SceneNode *const node : graph.GetAllNodes())
        {
            snapshot.poses.insert_or_assign(node->Id(), node->camera_pose);

            for (const algo::FeatureObservation &observation : node->GetObservations())
            {
                snapshot.tracks[observation.track_id].observations.push_back(
                    ObservationSnapshot{.node_id = node->Id(), .pt2d = observation.pt2d});
            }
        }

        return snapshot;
    }
}
