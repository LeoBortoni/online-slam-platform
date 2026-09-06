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
                Eigen::Index r = MatrixType::RowsAtCompileTime == Eigen::Dynamic ? 0 : MatrixType::RowsAtCompileTime;
                Eigen::Index c = MatrixType::ColsAtCompileTime == Eigen::Dynamic ? 0 : MatrixType::ColsAtCompileTime;
                return MatrixType(r, c);
            }

            size_t json_rows = j_mat.size();
            size_t json_cols = j_mat[0].size();

            bool rows_match = (MatrixType::RowsAtCompileTime == Eigen::Dynamic || static_cast<size_t>(MatrixType::RowsAtCompileTime) == json_rows);
            bool cols_match = (MatrixType::ColsAtCompileTime == Eigen::Dynamic || static_cast<size_t>(MatrixType::ColsAtCompileTime) == json_cols);

            if (rows_match && cols_match)
            {
                MatrixType mat(json_rows, json_cols);
                for (size_t r = 0; r < json_rows; ++r)
                {
                    const nlohmann::json &j_row = j_mat[r];
                    for (size_t c = 0; c < json_cols; ++c)
                    {
                        mat(r, c) = j_row[c].get<typename MatrixType::Scalar>();
                    }
                }
                return mat;
            }

            bool trans_rows_match = (MatrixType::RowsAtCompileTime == Eigen::Dynamic || static_cast<size_t>(MatrixType::RowsAtCompileTime) == json_cols);
            bool trans_cols_match = (MatrixType::ColsAtCompileTime == Eigen::Dynamic || static_cast<size_t>(MatrixType::ColsAtCompileTime) == json_rows);

            if (trans_rows_match && trans_cols_match)
            {
                MatrixType mat(json_cols, json_rows);
                for (size_t r = 0; r < json_rows; ++r)
                {
                    const nlohmann::json &j_row = j_mat[r];
                    for (size_t c = 0; c < json_cols; ++c)
                    {
                        mat(c, r) = j_row[c].get<typename MatrixType::Scalar>();
                    }
                }
                return mat;
            }

            throw std::runtime_error("JSON dimensions do not match Eigen matrix dimensions");
        }
    }

    std::vector<algo::FramesObsevationMatches> DeserializeFramesObservationMatches(const std::string &filepath)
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

        std::vector<algo::FramesObsevationMatches> observations;
        observations.reserve(root.size());

        for (size_t i = 0; i < root.size(); ++i)
        {
            const nlohmann::json &j_obs = root[i];
            algo::FramesObsevationMatches obs;

            obs.frame1_id = j_obs["frame1_id"].get<algo::FrameID>();
            obs.frame2_id = j_obs["frame2_id"].get<algo::FrameID>();
            obs.pts2d_1 = DeserializeEigenMatrix<Eigen::Matrix2Xd>(j_obs["pts2d_1"]);
            obs.pts2d_2 = DeserializeEigenMatrix<Eigen::Matrix2Xd>(j_obs["pts2d_2"]);

            size_t num_matches = static_cast<size_t>(obs.pts2d_1.cols());
            obs.feature_idx_1.resize(num_matches);
            obs.feature_idx_2.resize(num_matches);
            for (size_t j = 0; j < num_matches; ++j)
            {
                obs.feature_idx_1[j] = j;
                obs.feature_idx_2[j] = j;
            }

            observations.push_back(std::move(obs));
        }

        return observations;
    }
}