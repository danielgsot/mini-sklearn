#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include "msk/io/csv.h"

namespace {
    struct TempFileGuard {
        std::filesystem::path path;
        ~TempFileGuard() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    };
} // namespace

TEST(CsvTest, BasicMatrixWithoutHeader) {
    std::istringstream ss("1,2,3\n4,5,6\n");
    const msk::Matrix m = msk::read_csv(ss);

    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 3);
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(m(0, 2), 3.0);
    EXPECT_DOUBLE_EQ(m(1, 0), 4.0);
    EXPECT_DOUBLE_EQ(m(1, 1), 5.0);
    EXPECT_DOUBLE_EQ(m(1, 2), 6.0);
}

TEST(CsvTest, WithoutTrailingNewline) {
    std::istringstream ss("1,2\n3,4");
    const msk::Matrix m = msk::read_csv(ss);

    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(1, 1), 4.0);
}

TEST(CsvTest, SingleColumnMatrix) {
    std::istringstream ss("1\n2\n3\n");
    const msk::Matrix m = msk::read_csv(ss);

    ASSERT_EQ(m.rows(), 3);
    ASSERT_EQ(m.cols(), 1);
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(1, 0), 2.0);
    EXPECT_DOUBLE_EQ(m(2, 0), 3.0);
}

TEST(CsvTest, NegativeAndScientificNotation) {
    std::istringstream ss("-1.5,2e3\n-3.25e-2,4.0\n");
    const msk::Matrix m = msk::read_csv(ss);

    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_DOUBLE_EQ(m(0, 0), -1.5);
    EXPECT_DOUBLE_EQ(m(0, 1), 2000.0);
    EXPECT_DOUBLE_EQ(m(1, 0), -0.0325);
    EXPECT_DOUBLE_EQ(m(1, 1), 4.0);
}

TEST(CsvTest, SkipsHeader) {
    std::istringstream ss("a,b\n1,2\n");
    const msk::Matrix m = msk::read_csv(ss, ',', true);

    ASSERT_EQ(m.rows(), 1);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(0, 1), 2.0);
}

TEST(CsvTest, HandlesWindowsLineEndings) {
    std::istringstream ss("1,2\r\n3,4\r\n");
    const msk::Matrix m = msk::read_csv(ss);

    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(1, 1), 4.0);
}

TEST(CsvTest, IgnoresBlankAndWhitespaceOnlyLines) {
    std::istringstream ss("1,2\n\n3,4\n   \n\t\r\n");
    const msk::Matrix m = msk::read_csv(ss);

    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(1, 1), 4.0);
}

TEST(CsvTest, CustomDelimiterAndCellWhitespace) {
    std::istringstream ss("1;2\n3;4\n");
    const msk::Matrix m1 = msk::read_csv(ss, ';');
    ASSERT_EQ(m1.rows(), 2);
    ASSERT_EQ(m1.cols(), 2);
    EXPECT_DOUBLE_EQ(m1(1, 0), 3.0);

    std::istringstream ss_spaces(" 1.5 , 2 \n");
    const msk::Matrix m2 = msk::read_csv(ss_spaces);
    ASSERT_EQ(m2.rows(), 1);
    ASSERT_EQ(m2.cols(), 2);
    EXPECT_DOUBLE_EQ(m2(0, 0), 1.5);
    EXPECT_DOUBLE_EQ(m2(0, 1), 2.0);
}

TEST(CsvTest, ErrorMessageIncludesLineAndColumnWithHeader) {
    std::istringstream ss("a,b\n1,2\n3,x\n");
    try {
        msk::read_csv(ss, ',', true);
        FAIL() << "Expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("line 3"), std::string::npos) << msg;
        EXPECT_NE(msg.find("col 2"), std::string::npos) << msg;
    }
}

TEST(CsvTest, InconsistentColumnCountMessageReportsExpectedAndActual) {
    std::istringstream ss("1,2,3\n4,5\n");
    try {
        msk::read_csv(ss);
        FAIL() << "Expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("line 2"), std::string::npos) << msg;
        EXPECT_NE(msg.find("expected 3"), std::string::npos) << msg;
        EXPECT_NE(msg.find("got 2"), std::string::npos) << msg;
    }
}

TEST(CsvTest, ThrowsOnNonNumericOverflowAndHexValues) {
    std::istringstream ss_alpha("1,abc\n");
    EXPECT_THROW(msk::read_csv(ss_alpha), std::invalid_argument);

    std::istringstream ss_trailing("1.5abc\n");
    EXPECT_THROW(msk::read_csv(ss_trailing), std::invalid_argument);

    std::istringstream ss_quoted("\"1.5\",2.0\n");
    EXPECT_THROW(msk::read_csv(ss_quoted), std::invalid_argument);

    std::istringstream ss_overflow("1e999,2\n");
    EXPECT_THROW(msk::read_csv(ss_overflow), std::invalid_argument);

    std::istringstream ss_hex("0x1A,2\n");
    EXPECT_THROW(msk::read_csv(ss_hex), std::invalid_argument);
}

TEST(CsvTest, ThrowsOnEmptyFields) {
    std::istringstream ss_middle("1,,3\n");
    EXPECT_THROW(msk::read_csv(ss_middle), std::invalid_argument);

    std::istringstream ss_trailing("1,2,\n");
    EXPECT_THROW(msk::read_csv(ss_trailing), std::invalid_argument);

    std::istringstream ss_leading(",2,3\n");
    EXPECT_THROW(msk::read_csv(ss_leading), std::invalid_argument);
}

TEST(CsvTest, ThrowsOnNonFiniteValues) {
    std::istringstream ss_nan("nan,1\n");
    EXPECT_THROW(msk::read_csv(ss_nan), std::invalid_argument);

    std::istringstream ss_inf("inf,1\n");
    EXPECT_THROW(msk::read_csv(ss_inf), std::invalid_argument);

    std::istringstream ss_neg_inf("-Infinity,1\n");
    EXPECT_THROW(msk::read_csv(ss_neg_inf), std::invalid_argument);
}

TEST(CsvTest, ThrowsOnEmptyStreams) {
    std::istringstream ss_empty("");
    EXPECT_THROW(msk::read_csv(ss_empty, ',', false), std::invalid_argument);

    std::istringstream ss_empty_with_header("");
    EXPECT_THROW(msk::read_csv(ss_empty_with_header, ',', true), std::invalid_argument);

    std::istringstream ss_only_header("col1,col2\n");
    EXPECT_THROW(msk::read_csv(ss_only_header, ',', true), std::invalid_argument);
}

TEST(CsvTest, ReadCsvFileThrowsOnMissingFile) {
    const auto missing = std::filesystem::temp_directory_path() / "msk_non_existent_987654321.csv";
    EXPECT_THROW(msk::read_csv_file(missing.string()), std::runtime_error);
}

TEST(CsvTest, ReadCsvFileReadsValidFile) {
    const TempFileGuard guard{std::filesystem::temp_directory_path() / "msk_csv_valid_test.csv"};
    {
        std::ofstream out(guard.path);
        ASSERT_TRUE(out.is_open());
        out << "x,y\n10.0,20.0\n30.0,40.0\n";
    }

    const msk::Matrix m = msk::read_csv_file(guard.path.string(), ',', true);

    ASSERT_EQ(m.rows(), 2);
    ASSERT_EQ(m.cols(), 2);
    EXPECT_DOUBLE_EQ(m(0, 0), 10.0);
    EXPECT_DOUBLE_EQ(m(0, 1), 20.0);
    EXPECT_DOUBLE_EQ(m(1, 0), 30.0);
    EXPECT_DOUBLE_EQ(m(1, 1), 40.0);
}