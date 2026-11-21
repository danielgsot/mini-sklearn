#include "msk/model_selection/train_test_split.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <numeric>

namespace msk {
    namespace {
        std::vector<double> select_elements(const std::vector<double> &v, const std::vector<int> &indexes) {
            std::vector<double> result;
            result.reserve(indexes.size());
            for (int idx: indexes) {
                result.push_back(v[idx]);
            }
            return result;
        }
    }

    SplitResult train_test_split(const msk::Matrix &X, const std::vector<double> &y, double test_size,
                                 std::uint32_t random_state) {
        const int n = X.rows();
        if (static_cast<size_t>(n) != y.size()) {
            throw std::invalid_argument("Size mismatch between X and y.");
        }
        if (!(test_size > 0.0 && test_size < 1.0)) {
            throw std::invalid_argument("test_size must be strictly between 0 and 1.");
        }

        const int n_test = static_cast<int>(std::ceil(test_size * n));
        const int n_train = n - n_test;

        if (n_test == 0 || n_train == 0) {
            throw std::invalid_argument("Resulting split contains an empty set.");
        }

        std::vector<int> indexes(n);
        std::iota(indexes.begin(), indexes.end(), 0);


        std::mt19937 random_generator(random_state);
        std::shuffle(indexes.begin(), indexes.end(), random_generator);

        std::vector<int> test_indices(indexes.begin(), indexes.begin() + n_test);
        std::vector<int> train_indices(indexes.begin() + n_test, indexes.end());


        return SplitResult{
            X.select_rows(train_indices), X.select_rows(test_indices),
            select_elements(y, train_indices), select_elements(y, test_indices)
        };
    }
}
