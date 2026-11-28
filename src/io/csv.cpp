#include "msk/io/csv.h"
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstddef>
#include <stdexcept>
namespace {

}
namespace msk {
    Matrix read_csv(std::istream& in, char delimiter, bool has_header){
 {

        std::string line;

        if (has_header) {
            std::getline(in, line);
        }
        std::vector<double> value;
        while (std::getline(in, line)) {

        }

        }


    }


    msk::Matrix read_csv_file(const std::string& path, char delimiter, bool has_header); {
        std::ifstream file(path);
        return read_csv(file,delimiter,has_header);




    }

}