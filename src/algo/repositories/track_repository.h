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
        void Update(const Track &track);

        const Track &GetTrack(TrackID id) const;
        std::span<const Track *const> GetAllTracks() const;

    private:
        Atlas *atlas_;
    };
}