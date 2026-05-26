#pragma once

#include <vector>
#include <span>
#include <Eigen/Dense>

#include "algo/core.h"
#include "algo/atlas.h"

namespace algo
{
    class TrackRepository
    {
    public:
        explicit TrackRepository(Atlas *atlas);

        TrackID RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);
        std::vector<TrackID> RegisterTracks(const Eigen::Matrix3Xd &pts3d, const Descriptors &descriptors);

        const Track &GetTrack(TrackID id) const;
        std::span<const Track *const> GetAllTracks() const;

    private:
        Atlas *atlas_;
    };
}