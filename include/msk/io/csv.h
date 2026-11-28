#ifndef MINI_SKLEARN_CSV_H
#define MINI_SKLEARN_CSV_H

#include "msk/core/matrix.h"
#include <istream>
#include <string>
namespace msk{
    Matrix read_csv(std::istream& in, char delimiter = ',', bool has_header = false);
    Matrix read_csv_file(const std::string& path, char delimiter = ',', bool has_header = false);



}




#endif //MINI_SKLEARN_CSV_H
