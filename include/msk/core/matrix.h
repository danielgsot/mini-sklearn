#ifndef MINI_SKLEARN_MATRIX_H
#define MINI_SKLEARN_MATRIX_H
#include <vector>
namespace msk {
    class Matrix {
    private:
        int _rows;
        int _cols;
        std::vector<double> _data;

    public:
        Matrix(int rows, int cols);
        Matrix(int rows, int cols,std::vector<double> data);

        int rows() const;
        int cols() const;

        double operator()(int i, int j) const;
        double& operator()(int i, int j);

        Matrix operator+(const Matrix& m) const;
        Matrix operator-(const Matrix& m) const;
        Matrix operator*(const Matrix& m) const;
        Matrix operator*(double k) const;
        std::vector<double> operator*(const std::vector<double>& v) const;

        std::vector<double> row(int i) const;
        std::vector<double> column(int j) const;

        Matrix transpose() const;

        Matrix select_rows(const std::vector<int>& rows_indexes) const;


    };
}
#endif //MINI_SKLEARN_MATRIX_H
