#pragma once

#include <expected>
#include <optional>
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
        double min_homography_error_px = 5.0;
        std::optional<double> max_track_loss;
    };

    std::expected<CommandLineOptions, std::string> ParseCommandLine(int argc, const char *const *argv);
}
