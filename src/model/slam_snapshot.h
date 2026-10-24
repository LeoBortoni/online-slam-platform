#pragma once

#include "services/contracts/i_frame_provider.h"
#include "model/graph_snapshot.h"
#include "model/slam_state.h"

namespace model
{
    struct SlamSnapshot
    {
        services::Frame frame;
        SlamState state;
        GraphSnapshot graph;
    };
}
