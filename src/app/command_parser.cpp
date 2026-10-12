#include "app/command_parser.h"

#include <sstream>

#include <CLI/CLI.hpp>

namespace app
{
    std::expected<CommandLineOptions, std::string> ParseCommandLine(int argc, const char *const *argv)
    {
        CLI::App cli{"Incremental structure from motion pipeline"};
        CommandLineOptions options{};

        cli.add_option("--intrinsics", options.intrinsics_filepath, "Path to the camera intrinsics json.");
        cli.add_option("--video", options.video_filepath, "Path to the input video.");
        cli.add_option("--nominal", options.nominal_filepath, "Path to the nominal frame-match json.");
        cli.add_option("--refine", options.refine_enabled, "Run the local bundle adjustment on every new node.");
        cli.add_option("--features", options.detector_features, "Features the detector extracts per frame.");
        cli.add_option("--min-keyframe-confidence", options.min_keyframe_confidence, "Confidence (0-1) that the viewpoint moved enough to accept a keyframe.");

        cli.set_config("--config", "config/config.ini", "Read the parameters from a config file.");

        try
        {
            cli.parse(argc, argv);
        }
        catch (const CLI::ParseError &e)
        {
            std::stringstream buffer;
            cli.exit(e, buffer, buffer);
            return std::unexpected(buffer.str());
        }

        return options;
    }
}
