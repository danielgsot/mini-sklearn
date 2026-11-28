#include <gtest/gtest.h>
#include <algorithm>
#include <limits>
#include <vector>
#include "msk/model_selection/train_test_split.h"

namespace {
    msk::Matrix make_sample_X(int n = 10) {
        msk::Matrix X(n, 2);
        for (int i = 0; i < n; ++i) {
            X(i, 0) = static_cast<double>(i);
            X(i, 1) = static_cast<double>(i) * 2.0;
        }
        return X;
    }

    std::vector<double> make_sample_y(int n = 10) {
        std::vector<double> y(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            y[static_cast<size_t>(i)] = static_cast<double>(i) * 10.0;
        }
        return y;
    }
}

TEST(TrainTestSplitTest, ExpectedSizes) {
    const auto X = make_sample_X();
    const auto y = make_sample_y();
    const auto result = msk::train_test_split(X, y, 0.25, 42);

    EXPECT_EQ(result.X_train.rows(), 7);
    EXPECT_EQ(result.X_train.cols(), 2);
    EXPECT_EQ(result.y_train.size(), 7u);
    EXPECT_EQ(result.X_test.rows(), 3);
    EXPECT_EQ(result.X_test.cols(), 2);
    EXPECT_EQ(result.y_test.size(), 3u);
    EXPECT_EQ(result.X_train.rows() + result.X_test.rows(), X.rows());
}

TEST(TrainTestSplitTest, PartitionCompletenessAndDisjointness) {
    const auto X = make_sample_X();
    const auto y = make_sample_y();
    const auto result = msk::train_test_split(X, y, 0.25, 42);

    std::vector<int> indices_used;
    indices_used.reserve(10);

    for (int i = 0; i < result.X_train.rows(); ++i) {
        indices_used.push_back(static_cast<int>(result.X_train(i, 0)));
    }
    for (int i = 0; i < result.X_test.rows(); ++i) {
        indices_used.push_back(static_cast<int>(result.X_test(i, 0)));
    }

    std::sort(indices_used.begin(), indices_used.end());
    ASSERT_EQ(indices_used.size(), 10u);
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(indices_used[static_cast<size_t>(i)], i);
    }
}

TEST(TrainTestSplitTest, CorrectRowLabelPairing) {
    const auto X = make_sample_X();
    const auto y = make_sample_y();
    const auto result = msk::train_test_split(X, y, 0.25, 42);

    for (int i = 0; i < result.X_train.rows(); ++i) {
        EXPECT_DOUBLE_EQ(result.y_train[static_cast<size_t>(i)], result.X_train(i, 0) * 10.0);
        EXPECT_DOUBLE_EQ(result.X_train(i, 1), result.X_train(i, 0) * 2.0);
    }
    for (int i = 0; i < result.X_test.rows(); ++i) {
        EXPECT_DOUBLE_EQ(result.y_test[static_cast<size_t>(i)], result.X_test(i, 0) * 10.0);
        EXPECT_DOUBLE_EQ(result.X_test(i, 1), result.X_test(i, 0) * 2.0);
    }
}

TEST(TrainTestSplitTest, SeedDeterminismAndVariation) {
    const int n = 100;
    const auto X_large = make_sample_X(n);
    const auto y_large = make_sample_y(n);

    const auto r1 = msk::train_test_split(X_large, y_large, 0.25, 42);
    const auto r2 = msk::train_test_split(X_large, y_large, 0.25, 42);
    const auto r3 = msk::train_test_split(X_large, y_large, 0.25, 99);

    bool diff_found = false;
    for (int i = 0; i < r1.X_train.rows(); ++i) {
        EXPECT_DOUBLE_EQ(r1.X_train(i, 0), r2.X_train(i, 0));
        if (r1.X_train(i, 0) != r3.X_train(i, 0)) {
            diff_found = true;
        }
    }
    EXPECT_TRUE(diff_found);
}

TEST(TrainTestSplitTest, ValidationExceptions) {
    const auto X = make_sample_X();
    const auto y = make_sample_y();
    const std::vector<double> y_short(9, 0.0);

    EXPECT_THROW(msk::train_test_split(X, y_short), std::invalid_argument);
    EXPECT_THROW(msk::train_test_split(X, y, 0.0), std::invalid_argument);
    EXPECT_THROW(msk::train_test_split(X, y, 1.0), std::invalid_argument);
    EXPECT_THROW(msk::train_test_split(X, y, -0.2), std::invalid_argument);
    EXPECT_THROW(msk::train_test_split(X, y, 1.5), std::invalid_argument);
    EXPECT_THROW(msk::train_test_split(X, y, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(msk::train_test_split(X, y, std::numeric_limits<double>::infinity()), std::invalid_argument);

    const msk::Matrix X_one{1, 2};
    const std::vector<double> y_one{1.0};
    EXPECT_THROW(msk::train_test_split(X_one, y_one, 0.5), std::invalid_argument);

    const msk::Matrix X_empty{0, 2};
    const std::vector<double> y_empty{};
    EXPECT_THROW(msk::train_test_split(X_empty, y_empty, 0.5), std::invalid_argument);
}