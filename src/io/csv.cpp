#include "msk/io/csv.h"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

    std::string trim(const std::string& s) {
        std::size_t start = 0;
        while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
            ++start;
        }
        std::size_t end = s.size();
        while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
            --end;
        }
        return s.substr(start, end - start);
    }

    double parse_cell(const std::string& raw, std::size_t line_num, std::size_t col_num) {
        const std::string token = trim(raw);
        const std::string loc = " (line " + std::to_string(line_num) + ", col " + std::to_string(col_num) + ")";

        if (token.empty()) {
            throw std::invalid_argument("Empty field in CSV" + loc);
        }


        if (token.find_first_not_of("0123456789+-.eE") != std::string::npos) {
            throw std::invalid_argument("Invalid numeric value in CSV: '" + token + "'" + loc);
        }

        std::size_t pos = 0;
        double val = 0.0;
        try {
            val = std::stod(token, &pos);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("Invalid numeric value in CSV: '" + token + "'" + loc);
        } catch (const std::out_of_range&) {
            throw std::invalid_argument("Numeric value out of range in CSV: '" + token + "'" + loc);
        }

        if (pos != token.size()) {
            throw std::invalid_argument("Invalid trailing characters in CSV value: '" + token + "'" + loc);
        }
        if (!std::isfinite(val)) {
            throw std::invalid_argument("Non-finite numeric value (NaN/Inf) in CSV: '" + token + "'" + loc);
        }

        return val;
    }

    std::vector<double> parse_row(const std::string& line, char delimiter, std::size_t line_num) {
        std::vector<double> row;
        std::size_t start = 0;
        std::size_t col_num = 1;

        while (true) {
            const std::size_t pos = line.find(delimiter, start);
            if (pos == std::string::npos) {
                row.push_back(parse_cell(line.substr(start), line_num, col_num));
                break;
            }
            row.push_back(parse_cell(line.substr(start, pos - start), line_num, col_num));
            start = pos + 1;
            ++col_num;
        }

        return row;
    }

}

namespace msk {

    Matrix read_csv(std::istream& in, char delimiter, bool has_header) {
        std::string line;
        std::size_t line_num = 0;

        if (has_header) {
            if (!std::getline(in, line)) {
                throw std::invalid_argument("CSV stream is empty (missing header).");
            }
            ++line_num;
        }

        std::vector<double> values;
        int n_rows = 0;
        int n_cols = -1;

        while (std::getline(in, line)) {
            ++line_num;
            if (trim(line).empty()) {
                continue;
            }

            const std::vector<double> row = parse_row(line, delimiter, line_num);
            if (n_cols == -1) {
                n_cols = static_cast<int>(row.size());
            } else if (static_cast<int>(row.size()) != n_cols) {
                throw std::invalid_argument(
                    "Inconsistent number of columns at line " + std::to_string(line_num) +
                    ": expected " + std::to_string(n_cols) + ", got " + std::to_string(row.size())
                );
            }

            values.insert(values.end(), row.begin(), row.end());
            ++n_rows;
        }

        if (n_rows == 0) {
            throw std::invalid_argument("CSV contains no data rows.");
        }

        return Matrix(n_rows, n_cols, std::move(values));
    }

    Matrix read_csv_file(const std::string& path, char delimiter, bool has_header) {
        std::ifstream file(path);
        if (!file.is_open()) {
            throw std::runtime_error("Could not open CSV file: " + path);
        }
        return read_csv(file, delimiter, has_header);
    }

}