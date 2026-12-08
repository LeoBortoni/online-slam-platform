#pragma once

namespace model
{
    enum class SlamState
    {
        kIdle,
        kInitializing,
        kRunning,
        kLost,
        kLostBeyondRepair
    };
}
