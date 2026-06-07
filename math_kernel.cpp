#include "math_kernel.h"
#include <iostream>
#include <iomanip>
#include <random>
#include <cmath>
#include <algorithm>

namespace math {

    void generateData(std::vector<double>& A, std::vector<double>& b, int N) {
        // Використання сучасного генератора випадкових чисел
        std::mt19937 gen(42); // Фіксований seed для відтворюваності результатів
        std::uniform_real_distribution<double> dist(1.0, 10.0);

        for (int i = 0; i < N; ++i) {
            double row_sum = 0.0;
            
            // Генерація недіагональних елементів (коефіцієнти передачі авто)
            for (int j = 0; j < N; ++j) {
                if (i != j) {
                    double val = dist(gen);
                    A[i * N + j] = val;
                    row_sum += val;
                }
            }
            
            // Забезпечення строгої діагональної переваги (умова збіжності Якобі)
            // Діагональний елемент (власний автопарк) має бути більшим за суму інших
            A[i * N + i] = row_sum + dist(gen) + 10.0; 
            
            // Вектор зовнішніх поставок
            b[i] = dist(gen) * N * 100.0; 
        }
    }

    double jacobiStep(const std::vector<double>& local_A, 
                      const std::vector<double>& local_b, 
                      const std::vector<double>& x_old, 
                      std::vector<double>& x_new, 
                      int local_rows, 
                      int row_offset, 
                      int N) {
        
        double local_max_error = 0.0;

        for (int i = 0; i < local_rows; ++i) {
            int global_i = row_offset + i; // Визначення реального номера рядка у повній матриці
            double sigma = 0.0;

            for (int j = 0; j < N; ++j) {
                if (j != global_i) {
                    // 1D індексація: рядок i, стовпець j
                    sigma += local_A[i * N + j] * x_old[j];
                }
            }

            // Формула Якобі
            double a_ii = local_A[i * N + global_i];
            double new_val = (local_b[i] - sigma) / a_ii;
            
            // Збереження результату для свого рядка
            x_new[global_i] = new_val;

            // Обчислення похибки (різниця між новою та старою ітерацією)
            double current_error = std::abs(new_val - x_old[global_i]);
            local_max_error = std::max(local_max_error, current_error);
        }

        return local_max_error;
    }

    void printResults(const std::vector<double>& x, int N) {
        std::cout << "Equilibrium Fleet Distribution (x vector):\n";
        int display_limit = std::min(N, 20);
        for (int i = 0; i < display_limit; ++i) {
            int cars = std::round(x[i]);
            std::cout << "Hub [" << i << "]: " << cars << " cars\n";
        }
        if (N > 20) std::cout << "... and " << (N - 20) << " more hubs.\n";
        std::cout << std::endl;
    }

}