cmake_minimum_required(VERSION 3.10)
project(DealerNetworkMPI)

# Використовуємо сучасний стандарт
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Пошук MPI у системі
find_package(MPI REQUIRED)

# Список вихідних файлів
set(SOURCES
    main.cpp
    math_kernel.cpp
    mpi_router.cpp
)

# Створення виконуваного файлу
add_executable(${PROJECT_NAME} ${SOURCES})

# Прив'язка бібліотек MPI до нашого таргету
target_link_libraries(${PROJECT_NAME} PRIVATE MPI::MPI_CXX)