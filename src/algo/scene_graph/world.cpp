#include "algo/scene_graph/world.h"

#include <algorithm>
#include <cassert>
#include <ranges>
#include <utility>

namespace algo
{

    std::map<TrackID, Observation> &World::node_observations(FrameID id)
    {
        return nodes_.at(id).observations;
    }

    const std::map<TrackID, Observation> &World::node_observations(FrameID id) const
    {
        return nodes_.at(id).observations;
    }

    std::vector<FrameID> &World::track_observers(TrackID id)
    {
        return tracks_.at(id).observers;
    }

    const std::vector<FrameID> &World::track_observers(TrackID id) const
    {
        return tracks_.at(id).observers;
    }

    void World::AddNode(const Node &node)
    {
        auto [it, inserted] = nodes_.emplace(node.id, node);

        if (!inserted)
        {
            return;
        }

        for (const auto &[track_id, observation] : node.observations)
        {
            track_observers(track_id).push_back(node.id);
        }
    }

    TrackID World::RegisterTrack(const Eigen::Vector3d &pt3d, std::vector<Observation> observations)
    {
        const TrackID track_id = next_track_id_++;
        tracks_.emplace(track_id, Track{.id = track_id,
                                        .pt3d = pt3d,
                                        .observers = observations | std::views::transform(&Observation::id) | std::ranges::to<std::vector>()});

        for (Observation &observation : observations)
        {
            nodes_.at(observation.id).observations.insert_or_assign(track_id, std::move(observation));
        }

        return track_id;
    }

    // If new tracks are observed, these are here updated in the respective Track::observers;
    void World::UpdateNode(const Node &new_node)
    {
        Node &old_node = nodes_.at(new_node.id);
        auto erase_outcast_old_tracks = [&]()
        {
            for (const auto &[track_id, observation] : old_node.observations)
            {
                if (!new_node.observations.contains(track_id))
                {
                    std::erase(track_observers(track_id), new_node.id);
                }
            }
        };
        auto add_new_tracks = [&]()
        {
            for (const auto &[track_id, observation] : new_node.observations)
            {
                if (!old_node.observations.contains(track_id))
                {
                    track_observers(track_id).push_back(new_node.id);
                }
            }
        };

        erase_outcast_old_tracks();
        add_new_tracks();

        old_node = new_node;
    }

    // If new Track::observers are added, and the respective nodes do not observe the track, an assert will be thrown.
    // Call `UpdateNode` before UpdateTrack.
    void World::UpdateTrack(const Track &new_track)
    {
        Track &old_track = tracks_.at(new_track.id);
        auto erase_outcast_old_observations = [&]()
        {
            for (FrameID frame_id : old_track.observers)
            {
                if (!std::ranges::contains(new_track.observers, frame_id))
                {
                    node_observations(frame_id).erase(new_track.id);
                }
            }
        };
        auto assert_new_observers_observe = [&]()
        {
            for (FrameID frame_id : new_track.observers)
            {
                if (!std::ranges::contains(old_track.observers, frame_id))
                {
                    assert(node_observations(frame_id).contains(new_track.id));
                }
            }
        };

        erase_outcast_old_observations();
        assert_new_observers_observe();

        old_track = new_track;
    }

    algo::Nodes World::GetNodes(std::vector<FrameID> ids) const
    {
        algo::Nodes scenes;

        for (FrameID id : ids)
        {
            scenes.try_emplace(id, nodes_.at(id));
        }

        return scenes;
    }

    algo::Tracks World::GetTracks(std::vector<TrackID> ids) const
    {
        algo::Tracks tracks;

        for (TrackID id : ids)
        {
            tracks.try_emplace(id, tracks_.at(id));
        }

        return tracks;
    }

    algo::Tracks World::GetTracksForNodes(std::vector<FrameID> node_ids) const
    {
        algo::Tracks tracks;

        for (FrameID node_id : node_ids)
        {
            for (const auto &[track_id, observation] : node_observations(node_id))
            {
                tracks.try_emplace(track_id, tracks_.at(track_id));
            }
        }

        return tracks;
    }

    std::vector<FrameID> World::ListAllNodes() const
    {
        std::vector<FrameID> node_ids;
        node_ids.reserve(nodes_.size());
        for (auto &[id, node] : nodes_)
        {
            node_ids.push_back(id);
        }
        return node_ids;
    }
}
