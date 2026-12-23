#pragma once

#include "services/contracts/i_frame_provider.h"
#include "model/slam_state.h"
#include "model/world_update.h"

namespace model
{
    struct SlamSnapshot
    {
        services::Frame frame;
        SlamState state;
        WorldUpdate world_update;
    };
}
