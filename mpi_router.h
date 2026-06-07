#pragma once

#include <vector>

namespace router {

    // Розрахунок параметрів для векторної розсилки нерівномірних блоків даних
    void calculateDisplacements(int N, 
                                int size, 
                                std::vector<int>& sendcounts, 
                                std::vector<int>& displs,
                                std::vector<int>& row_counts,
                                std::vector<int>& row_displs);

    // Розподіл матриці A та вектора b між усіма процесами
    void scatterData(const std::vector<double>& global_A, 
                     std::vector<double>& local_A, 
                     const std::vector<double>& global_b, 
                     std::vector<double>& local_b, 
                     const std::vector<int>& sendcounts, 
                     const std::vector<int>& displs, 
                     const std::vector<int>& row_counts,
                     const std::vector<int>& row_displs,
                     int rank);

    // Синхронізація результатів ітерації та знаходження глобальної похибки
    double syncIteration(std::vector<double>& x_new, 
                         double local_error, 
                         const std::vector<int>& row_counts, 
                         const std::vector<int>& row_displs, 
                         int rank);

}