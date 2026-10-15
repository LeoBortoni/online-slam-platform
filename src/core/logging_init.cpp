#include "core/logging_init.h"

#include <algorithm>
#include <vector>

#include <glog/logging.h>

namespace core
{
    namespace
    {
        void PruneOldLogs(const std::filesystem::path &log_dir)
        {
            std::vector<std::filesystem::directory_entry> files;
            for (const std::filesystem::directory_entry &entry : std::filesystem::directory_iterator(log_dir))
            {
                if (entry.is_regular_file())
                {
                    files.push_back(entry);
                }
            }

            std::sort(files.begin(), files.end(), [](const auto &a, const auto &b)
                      { return a.last_write_time() < b.last_write_time(); });

            constexpr size_t kMaxLogFiles = 3;
            while (files.size() >= kMaxLogFiles)
            {
                std::filesystem::remove(files.front().path());
                files.erase(files.begin());
            }
        }
    }

    void InitLogging(const char *program_name, const std::filesystem::path &log_dir)
    {
        std::filesystem::create_directories(log_dir);
        PruneOldLogs(log_dir);

        FLAGS_log_dir = log_dir.string();
        google::InitGoogleLogging(program_name);

        // route every severity into the single INFO file, so each run produces exactly one log file
        google::SetLogDestination(google::GLOG_WARNING, "");
        google::SetLogDestination(google::GLOG_ERROR, "");
        google::SetLogDestination(google::GLOG_FATAL, "");
    }
}
