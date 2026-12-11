#pragma once

#include <string_view>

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

    constexpr std::string_view ToString(SlamState state)
    {
        switch (state)
        {
        case SlamState::kIdle:
            return "idle";
        case SlamState::kInitializing:
            return "initializing";
        case SlamState::kRunning:
            return "running";
        case SlamState::kLost:
            return "lost";
        case SlamState::kLostBeyondRepair:
            return "lost beyond repair";
        }

        return "unknown";
    }
}
