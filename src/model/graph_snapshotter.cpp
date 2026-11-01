#include "model/graph_snapshotter.h"

#include <map>

namespace model
{
    namespace
    {
        std::map<algo::FrameID, algo::CameraPose> SnapshotPoses(const algo::Nodes &scenes)
        {
            std::map<algo::FrameID, algo::CameraPose> poses;

            for (const auto &[node_id, node] : scenes)
            {
                poses.insert_or_assign(node_id, node.pose);
            }

            return poses;
        }

        TrackSnapshot SnapshotTrack(const algo::Track &track, const algo::Nodes &scenes)
        {
            TrackSnapshot snapshot{.pt3d = track.pt3d, .observations = {}};

            for (algo::FrameID observer : track.observers)
            {
                snapshot.observations.push_back(
                    ObservationSnapshot{.node_id = observer, .pt2d = scenes.at(observer).observations.at(track.id).pt2d});
            }

            return snapshot;
        }

        std::map<algo::TrackID, TrackSnapshot> SnapshotTracks(const algo::Tracks &tracks, const algo::Nodes &scenes)
        {
            std::map<algo::TrackID, TrackSnapshot> snapshots;

            for (const auto &[track_id, track] : tracks)
            {
                snapshots.emplace(track_id, SnapshotTrack(track, scenes));
            }

            return snapshots;
        }
    }

    GraphSnapshot TakeGraphSnapshot(const algo::World &world)
    {
        const algo::Nodes scenes = world.AllNodes();

        return GraphSnapshot{.poses = SnapshotPoses(scenes), .tracks = SnapshotTracks(world.AllTracks(), scenes)};
    }
}
