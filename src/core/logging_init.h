#pragma once

#include <filesystem>

namespace core
{
    void InitLogging(const char *program_name, const std::filesystem::path &log_dir);
}
