#include <mpi.h>
#include <iostream>
#include <vector>
#include <iomanip>

#include "math_kernel.h"
#include "mpi_router.h"

int main(int argc, char** argv) {
    // 1. Ініціалізація середовища MPI
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 0;
    double epsilon = 0.0;

    // 2. Ввід конфігурації (Тільки головний процес)
    if (rank == 0) {
        std::cout << "--- Dealer Network Balancing (MPI) ---\n";
        std::cout << "Active nodes: " << size << "\n";
        
        std::cout << "Enter number of branches (N): ";
        if (!(std::cin >> N)) { MPI_Abort(MPI_COMM_WORLD, 1); }
        
        std::cout << "Enter target precision (e.g., 0.001): ";
        if (!(std::cin >> epsilon)) { MPI_Abort(MPI_COMM_WORLD, 1); }
    }

    // 3. Синхронізація базових параметрів для всіх процесів
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&epsilon, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 4. Виділення пам'яті для глобальних даних та їх генерація (Тільки Rank 0)
    std::vector<double> global_A;
    std::vector<double> global_b;
    
    if (rank == 0) {
        global_A.resize(N * N);
        global_b.resize(N);
        math::generateData(global_A, global_b, N);
    }

    // 5. Розрахунок декомпозиції (Маршрутизація)
    std::vector<int> sendcounts(size);
    std::vector<int> displs(size);
    std::vector<int> row_counts(size);
    std::vector<int> row_displs(size);
    
    router::calculateDisplacements(N, size, sendcounts, displs, row_counts, row_displs);

    // 6. Виділення локальної пам'яті (Для кожного процесу)
    int local_rows = row_counts[rank]; 
    int row_offset = row_displs[rank]; // Реальний стартовий індекс рядка у великій матриці
    
    std::vector<double> local_A(sendcounts[rank]);
    std::vector<double> local_b(local_rows);
    
    // Вектор x потрібен повний на кожному процесі
    std::vector<double> x_old(N, 0.0); 
    std::vector<double> x_new(N, 0.0); 

    // 7. Фаза розсилки (Scatter)
    router::scatterData(global_A, local_A, global_b, local_b, 
                        sendcounts, displs, row_counts, row_displs, rank);

    // 8. ОБЧИСЛЮВАЛЬНЕ ЯДРО
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    int iterations = 0;
    double global_error = epsilon + 1.0; 

    // Ітераційний цикл Якобі
    while (global_error > epsilon) {
        // Локальний розрахунок
        double local_error = math::jacobiStep(local_A, local_b, x_old, x_new, local_rows, row_offset, N);
        
        // Синхронізація результатів та пошук максимальної похибки
        global_error = router::syncIteration(x_new, local_error, row_counts, row_displs, rank);
        
        // Оновлення вектора для наступного кроку
        x_old = x_new;
        iterations++;
        
        if (iterations > 100000) {
            if (rank == 0) std::cout << "Warning: Maximum iterations reached. System might diverge.\n";
            break;
        }
    }

    double end_time = MPI_Wtime();

    // 9. Вивід метрик (Тільки Rank 0)
    if (rank == 0) {
        std::cout << "\n--- Calculation Finished ---\n";
        std::cout << "Total Iterations: " << iterations << "\n";
        std::cout << "Execution Time: " << std::fixed << std::setprecision(5) << (end_time - start_time) << " sec\n\n";
        math::printResults(x_new, N);
    }

    MPI_Finalize();
    return 0;
}