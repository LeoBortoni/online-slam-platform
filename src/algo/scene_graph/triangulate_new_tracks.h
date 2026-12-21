#pragma once

#include <vector>

#include "algo/intrinsics.h"
#include "algo/scene_graph/world.h"
#include "algo/frames_observation.h"
#include "algo/metrics/reproj_error.h"

namespace algo
{

    struct NewTracksStatistics
    {
        std::vector<TrackID> new_tracks;
        ReprojErrorResult reprojection_1;
        ReprojErrorResult reprojection_2;
        double median_parallax_deg;
    };

    NewTracksStatistics TriangulateNewTracks(World &world, const Intrinsics &intrinsics, const FramesObsevationMatches &obs);

}
