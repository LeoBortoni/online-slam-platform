#include "algo/track/track_repository.h"

namespace algo
{
    TrackRepository::TrackRepository(Atlas *atlas) : atlas_(atlas)
    {
    }

    TrackID TrackRepository::RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        Track track = atlas_->CreateTrack(pt3d, descriptor);
        atlas_->AddTrack(track);
        return track.id;
    }

    const Track &TrackRepository::GetTrack(TrackID id) const
    {
        return atlas_->GetTrack(id);
    }

    std::span<const Track *const> TrackRepository::GetAllTracks() const
    {
        return atlas_->GetAllTracks();
    }

    std::vector<TrackID> TrackRepository::RegisterTracks(const Eigen::Matrix3Xd &pts3d, const Descriptors &descriptors)
    {
        std::vector<TrackID> ids;
        ids.reserve(pts3d.cols());

        for (size_t i = 0; i < static_cast<size_t>(pts3d.cols()); i++)
        {
            TrackID id = RegisterTrack(pts3d.col(i), descriptors.col(i).transpose());
            ids.push_back(id);
        }

        return ids;
    }
}