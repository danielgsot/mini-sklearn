#ifndef MINI_SKLEARN_TRAIN_TEST_SPLIT_H
#define MINI_SKLEARN_TRAIN_TEST_SPLIT_H
#include <cstdint>
#include <vector>

#include "msk/core/matrix.h"

namespace msk {
    struct SplitResult {
        msk::Matrix X_train;
        msk::Matrix X_test;
        std::vector<double> y_train;
        std::vector<double> y_test;
    };

    SplitResult train_test_split(const msk::Matrix& X, const std::vector<double>& y, double test_size = 0.25, std::uint32_t random_state = 42);
}

#endif //MINI_SKLEARN_TRAIN_TEST_SPLIT_H
