#pragma once

#include <expected>
#include <string>

namespace app
{
    struct CommandLineOptions
    {
        std::string intrinsics_filepath;
        std::string video_filepath;
        std::string nominal_filepath;
        bool refine_enabled = true;
        int detector_features = 2000;
        double min_keyframe_confidence = 0.5;
    };

    std::expected<CommandLineOptions, std::string> ParseCommandLine(int argc, const char *const *argv);
}
