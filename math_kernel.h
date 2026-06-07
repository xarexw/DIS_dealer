#pragma once

#include <vector>

namespace math {

    // Генерація логістичної матриці A та вектора поставок b
    void generateData(std::vector<double>& A, std::vector<double>& b, int N);

    // Виконання однієї ітерації методу Якобі для локального блоку рядків
    // Повертає локальну максимальну похибку
    double jacobiStep(const std::vector<double>& local_A, 
                      const std::vector<double>& local_b, 
                      const std::vector<double>& x_old, 
                      std::vector<double>& x_new, 
                      int local_rows, 
                      int row_offset, 
                      int N);

    // Виведення результатів
    void printResults(const std::vector<double>& x, int N);

}