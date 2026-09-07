#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/frames_observation.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/repositories/track_repository.h"

namespace algo
{

    class TrackServices
    {
    public:
        TrackServices(TrackRepository &track_repo);

        struct Observations
        {
            FeatureObservation node1_obs;
            FeatureObservation node2_obs;
        };
        Observations RegisterCorrespondence(const FeatureCorrespondence &match,
                                            const Eigen::Vector3d &pt3d,
                                            const Descriptor &descriptor);

        TrackID RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);
        void Update(const Track &track);
        const Track &GetTrack(TrackID id) const;
        std::span<const Track *const> GetAllTracks() const;

    private:
        TrackRepository &track_repo_;
    };
}
