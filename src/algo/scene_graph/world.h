#pragma once

#include <vector>

#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{
    class World
    {
    public:
        void AddNode(const Node &node);
        TrackID RegisterTrack(const Eigen::Vector3d &pt3d, std::vector<Observation> observations);

        void UpdateNode(const Node &node);
        void UpdateTrack(const Track &track);

        bool Empty() const { return nodes_.empty(); }

        Node GetNode(FrameID id) const { return nodes_.at(id); }
        Track GetTrack(TrackID id) const { return tracks_.at(id); }

        algo::Nodes GetNodes(std::vector<FrameID> ids) const;
        algo::Tracks GetTracks(std::vector<TrackID> ids) const;
        algo::Tracks GetTracksForNodes(std::vector<FrameID> node_ids) const;

        std::vector<FrameID> ListAllNodes() const;

        algo::Nodes AllNodes() const { return nodes_; }
        algo::Tracks AllTracks() const { return tracks_; }

    private:
        std::map<TrackID, Observation> &node_observations(FrameID id);
        const std::map<TrackID, Observation> &node_observations(FrameID id) const;
        std::vector<FrameID> &track_observers(TrackID id);
        const std::vector<FrameID> &track_observers(TrackID id) const;

        algo::Nodes nodes_;
        algo::Tracks tracks_;
        TrackID next_track_id_{0};
    };
}
