#include "services/serializer.h"

#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>

#include <Eigen/Dense>
#include <nlohmann/json.hpp>

#include "algo/frames_observation.h"

namespace services
{
    namespace
    {
        template <typename MatrixType>
        MatrixType DeserializeEigenMatrix(const nlohmann::json &j_mat)
        {
            if (j_mat.empty())
            {
                int rows = MatrixType::RowsAtCompileTime == Eigen::Dynamic ? 0 : MatrixType::RowsAtCompileTime;
                return MatrixType(rows, 0);
            }

            size_t rows = j_mat.size();
            size_t cols = j_mat[0].size();

            int actual_rows = MatrixType::RowsAtCompileTime == Eigen::Dynamic ? rows : MatrixType::RowsAtCompileTime;
            MatrixType mat(actual_rows, cols);

            for (size_t r = 0; r < rows; ++r)
            {
                const nlohmann::json &j_row = j_mat[r];
                for (size_t c = 0; c < cols; ++c)
                {
                    mat(r, c) = j_row[c].get<typename MatrixType::Scalar>();
                }
            }

            return mat;
        }
    }

    std::vector<algo::FramesObsevation> DeserializeFramesObservation(const std::string &filepath)
    {
        std::ifstream ifs(filepath);
        if (!ifs.is_open())
        {
            throw std::runtime_error("Failed to open file: " + filepath);
        }

        nlohmann::json root;
        ifs >> root;

        if (!root.is_array())
        {
            throw std::runtime_error("Invalid JSON format: root is not an array");
        }

        std::vector<algo::FramesObsevation> observations;
        observations.reserve(root.size());

        for (size_t i = 0; i < root.size(); ++i)
        {
            const nlohmann::json &j_obs = root[i];
            algo::FramesObsevation obs;

            obs.frame1_id = j_obs["frame1_id"].get<algo::FrameID>();
            obs.frame2_id = j_obs["frame2_id"].get<algo::FrameID>();
            obs.pts2d_1 = DeserializeEigenMatrix<Eigen::Matrix2Xd>(j_obs["pts2d_1"]);
            obs.pts2d_2 = DeserializeEigenMatrix<Eigen::Matrix2Xd>(j_obs["pts2d_2"]);

            observations.push_back(std::move(obs));
        }

        return observations;
    }
}