#include "mpi_router.h"
#include <mpi.h>

namespace router {

    void calculateDisplacements(int N, 
                                int size, 
                                std::vector<int>& sendcounts, 
                                std::vector<int>& displs,
                                std::vector<int>& row_counts,
                                std::vector<int>& row_displs) {
        
        int base_rows = N / size;
        int remainder = N % size;
        int current_displ_elements = 0;
        int current_displ_rows = 0;

        for (int i = 0; i < size; ++i) {
            // Розподіл залишку: перші процеси отримують на 1 рядок більше
            int rows_for_process = base_rows + (i < remainder ? 1 : 0);
            
            row_counts[i] = rows_for_process;
            row_displs[i] = current_displ_rows;
            
            sendcounts[i] = rows_for_process * N; // Кількість елементів (ячейок матриці)
            displs[i] = current_displ_elements;   // Зміщення в одномірному масиві
            
            current_displ_rows += rows_for_process;
            current_displ_elements += sendcounts[i];
        }
    }

    void scatterData(const std::vector<double>& global_A, 
                     std::vector<double>& local_A, 
                     const std::vector<double>& global_b, 
                     std::vector<double>& local_b, 
                     const std::vector<int>& sendcounts, 
                     const std::vector<int>& displs, 
                     const std::vector<int>& row_counts,
                     const std::vector<int>& row_displs,
                     int rank) {
        
        // Розсилка матриці А (розміри блоків у кількості елементів)
        // Тільки Rank 0 читає global_A, інші процеси передають nullptr/порожній масив як джерело
        MPI_Scatterv(global_A.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                     local_A.data(), sendcounts[rank], MPI_DOUBLE,
                     0, MPI_COMM_WORLD);

        // Розсилка вектора b (розміри блоків у кількості рядків)
        MPI_Scatterv(global_b.data(), row_counts.data(), row_displs.data(), MPI_DOUBLE,
                     local_b.data(), row_counts[rank], MPI_DOUBLE,
                     0, MPI_COMM_WORLD);
    }

    double syncIteration(std::vector<double>& x_new, 
                         double local_error, 
                         const std::vector<int>& row_counts, 
                         const std::vector<int>& row_displs, 
                         int rank) {
        
        double global_error = 0.0;

        // 1. Збір шматків вектора x у єдиний цілий вектор
        // MPI_IN_PLACE дозволяє не створювати додаткові буфери: кожен процес 
        // просто каже MPI "візьми мої дані з x_new і розклади всім іншим туди ж"
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                       x_new.data(), row_counts.data(), row_displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        // 2. Пошук максимальної похибки у мережі
        // Всі процеси скидають свою local_error, MPI знаходить максимум і повертає всім у global_error
        MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        return global_error;
    }

}