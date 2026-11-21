#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

#include "test_utils.h"
#include "msk/core/matrix.h"

using msk::Matrix;
using testing::ExpectMatrixNear;

TEST(Matrix, BuildWithZeros) {
    Matrix m(2, 3);
    EXPECT_EQ(m.rows(), 2);
    EXPECT_EQ(m.cols(), 3);
    for (int i = 0; i < m.rows(); i++)
        for (int j = 0; j < m.cols(); j++)
            EXPECT_DOUBLE_EQ(m(i, j), 0.0);
}

TEST(Matrix, WriteAndRead) {
    Matrix m(2, 3);
    m(1, 2) = 7.5;
    EXPECT_DOUBLE_EQ(m(1, 2), 7.5);
    EXPECT_DOUBLE_EQ(m(0, 0), 0.0);
}

TEST(Matrix, RowMajorLayout) {
    const Matrix m(2, 3, {1, 2, 3, 4, 5, 6});
    EXPECT_DOUBLE_EQ(m(0, 2), 3.0);
    EXPECT_DOUBLE_EQ(m(1, 0), 4.0);
}

TEST(Matrix, BuildWithWrongDataSizeThrows) {
    EXPECT_THROW(Matrix(2, 3, {1, 2, 3, 4}), std::invalid_argument);
}

TEST(Matrix, NegativeDimensionsThrow) {
    EXPECT_THROW(Matrix(-1, 3), std::invalid_argument);
    EXPECT_THROW(Matrix(3, -1), std::invalid_argument);
    EXPECT_THROW(Matrix(-1, -2, {1, 2}), std::invalid_argument);
}

TEST(Matrix, TransposeNonSquare) {
    const Matrix m(3, 2, {1, 2, 3, 4, 5, 6});
    const Matrix t = m.transpose();

    ASSERT_EQ(t.rows(), 2);
    ASSERT_EQ(t.cols(), 3);
    for (int i = 0; i < m.rows(); i++)
        for (int j = 0; j < m.cols(); j++)
            EXPECT_DOUBLE_EQ(t(j, i), m(i, j));
}

TEST(Matrix, TransposeTwiceGivesOriginal) {
    const Matrix m(2, 3, {1, 2, 3, 4, 5, 6});
    ExpectMatrixNear(m.transpose().transpose(), m);
}

TEST(Matrix, AdditionAndSubtraction) {
    const Matrix m1(2, 2, {7, 5, 9, 8});
    const Matrix m2(2, 2, {2, 1, 1, 4});

    ExpectMatrixNear(m1 + m2, Matrix(2, 2, {9, 6, 10, 12}));
    ExpectMatrixNear(m1 - m2, Matrix(2, 2, {5, 4, 8, 4}));
}

TEST(Matrix, OperationsDoNotModifyOperands) {
    const Matrix m1(2, 2, {1, 2, 3, 4});
    const Matrix m2(2, 2, {5, 6, 7, 8});
    const Matrix a = m1;
    const Matrix b = m2;
    (void) (a + b);
    (void) (a - b);
    (void) (a * b);
    ExpectMatrixNear(a, m1);
    ExpectMatrixNear(b, m2);
}

TEST(Matrix, MultiplySquareByVector) {
    const Matrix m1(2, 2, {7, 5, 4, 2});
    const Matrix m2(2, 1, {1, 3});

    ExpectMatrixNear(m1 * m2, Matrix(2, 1, {22, 10}));
}

TEST(Matrix, MultiplyRectangular) {
    const Matrix a(2, 3, {
                       7, 5, 9,
                       8, 2, 5
                   });
    const Matrix b(3, 4, {
                       1, 0, 2, 3,
                       4, 5, 7, 1,
                       5, 1, 3, 3
                   });

    const Matrix expected(2, 4, {
                              72, 34, 76, 53,
                              41, 15, 45, 41
                          });
    ExpectMatrixNear(a * b, expected);
}

TEST(Matrix, MultiplyByIdentity) {
    const Matrix m(2, 2, {7, 5, 9, 8});
    const Matrix identity(2, 2, {1, 0, 0, 1});

    ExpectMatrixNear(m * identity, m);
    ExpectMatrixNear(identity * m, m);
}

TEST(Matrix, MultiplicationIsNotCommutative) {
    const Matrix a(2, 2, {1, 2, 3, 4});
    const Matrix b(2, 2, {0, 1, 1, 0});

    ExpectMatrixNear(a * b, Matrix(2, 2, {2, 1, 4, 3}));
    ExpectMatrixNear(b * a, Matrix(2, 2, {3, 4, 1, 2}));
}

TEST(Matrix, ScalarMultiplication) {
    const Matrix m(2, 2, {2.0, -3.5, 4.0, 0.0});

    ExpectMatrixNear(m * 2.0, Matrix(2, 2, {4.0, -7.0, 8.0, 0.0}));
}

TEST(Matrix, IncompatibleDimensionsThrow) {
    const Matrix m2x2(2, 2, {1, 2, 3, 4});
    const Matrix m3x4(3, 4, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

    EXPECT_THROW(m2x2 + m3x4, std::invalid_argument);
    EXPECT_THROW(m2x2 - m3x4, std::invalid_argument);
    EXPECT_THROW(m3x4 * m2x2, std::invalid_argument);
    EXPECT_THROW(m2x2 * m3x4, std::invalid_argument);
}

TEST(Matrix, GetRowAndColumnVectors) {
    const Matrix m(2, 3, {1.0, 2.0, 3.0,
                          4.0, 5.0, 6.0});

    std::vector<double> expected_row0 = {1.0, 2.0, 3.0};
    std::vector<double> expected_row1 = {4.0, 5.0, 6.0};

    EXPECT_EQ(m.row(0), expected_row0);
    EXPECT_EQ(m.row(1), expected_row1);

    std::vector<double> expected_col0 = {1.0, 4.0};
    std::vector<double> expected_col1 = {2.0, 5.0};
    std::vector<double> expected_col2 = {3.0, 6.0};

    EXPECT_EQ(m.column(0), expected_col0);
    EXPECT_EQ(m.column(1), expected_col1);
    EXPECT_EQ(m.column(2), expected_col2);
}

TEST(Matrix, MultiplyMatrixByStdVector2x3) {
    Matrix m(2, 3, {1, 2, 3, 4, 5, 6});
    std::vector<double> v = {1.0, 2.0, 3.0};
    std::vector<double> expected = {14.0, 32.0};

    EXPECT_EQ(m * v, expected);
}

TEST(Matrix, MultiplyMatrixByStdVector4x2) {
    Matrix m(4, 2, {1, 2, 3, 4, 5, 6, 7, 8});
    std::vector<double> v = {1.0, 2.0};
    std::vector<double> expected = {5.0, 11.0, 17.0, 23.0};

    EXPECT_EQ(m * v, expected);
}

TEST(Matrix, MultiplyMatrixByStdVectorInvalidSizeThrows) {
    Matrix m(2, 3);
    std::vector<double> v = {1.0, 2.0};

    EXPECT_THROW(m * v, std::invalid_argument);
}

TEST(Matrix, MultiplyMatrixByStdVectorBasisExtractsFirstColumn) {
    Matrix m(2, 3, {1, 2, 3, 4, 5, 6});
    std::vector<double> v = {1.0, 0.0, 0.0};
    std::vector<double> expected = {1.0, 4.0};

    EXPECT_EQ(m * v, expected);
}


TEST(MatrixTest, SelectRows) {
    msk::Matrix m(3, 2);
    m(0, 0) = 1.0; m(0, 1) = 2.0;
    m(1, 0) = 3.0; m(1, 1) = 4.0;
    m(2, 0) = 5.0; m(2, 1) = 6.0;

    std::vector<int> indices = {2, 0, 2};
    msk::Matrix selected = m.select_rows(indices);

    EXPECT_EQ(selected.rows(), 3);
    EXPECT_EQ(selected.cols(), 2);
    EXPECT_EQ(selected(0, 0), 5.0);
    EXPECT_EQ(selected(0, 1), 6.0);
    EXPECT_EQ(selected(1, 0), 1.0);
    EXPECT_EQ(selected(2, 0), 5.0);

    EXPECT_THROW(m.select_rows({3}), std::out_of_range);
    EXPECT_THROW(m.select_rows({-1}), std::out_of_range);
}


TEST(MatrixTest, SelectRowsValidAndDuplicates) {
    msk::Matrix m(3, 2);
    m(0, 0) = 1.0; m(0, 1) = 2.0;
    m(1, 0) = 3.0; m(1, 1) = 4.0;
    m(2, 0) = 5.0; m(2, 1) = 6.0;

    // Reordena filas y repite el índice 2 (muestreo con reemplazo)
    const std::vector<int> row_indices = {2, 0, 2, 1};
    const msk::Matrix selected = m.select_rows(row_indices);

    ASSERT_EQ(selected.rows(), 4);
    ASSERT_EQ(selected.cols(), 2);

    // Fila 0 -> original 2
    EXPECT_DOUBLE_EQ(selected(0, 0), 5.0);
    EXPECT_DOUBLE_EQ(selected(0, 1), 6.0);

    // Fila 1 -> original 0
    EXPECT_DOUBLE_EQ(selected(1, 0), 1.0);
    EXPECT_DOUBLE_EQ(selected(1, 1), 2.0);

    // Fila 2 -> original 2 (repetida)
    EXPECT_DOUBLE_EQ(selected(2, 0), 5.0);
    EXPECT_DOUBLE_EQ(selected(2, 1), 6.0);

    // Fila 3 -> original 1
    EXPECT_DOUBLE_EQ(selected(3, 0), 3.0);
    EXPECT_DOUBLE_EQ(selected(3, 1), 4.0);
}

TEST(MatrixTest, SelectRowsEmptyIndices) {
    msk::Matrix m(3, 2);
    const msk::Matrix selected = m.select_rows({});

    EXPECT_EQ(selected.rows(), 0);
    EXPECT_EQ(selected.cols(), 2);
}

TEST(MatrixTest, SelectRowsOutOfRangeThrows) {
    msk::Matrix m(3, 2);

    EXPECT_THROW(m.select_rows({-1}), std::out_of_range);
    EXPECT_THROW(m.select_rows({3}), std::out_of_range);
    EXPECT_THROW(m.select_rows({0, 1, 5}), std::out_of_range);

    msk::Matrix empty_m(0, 2);
    EXPECT_THROW(empty_m.select_rows({0}), std::out_of_range);
}