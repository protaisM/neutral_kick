cmake_minimum_required(VERSION 3.10)
project(3D_Terms)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenMP REQUIRED)

add_compile_options(-fopenmp -Wall -Wpedantic -Wextra -g)
add_compile_options(-O3)
add_executable(test_distr_fct test_distr_fct.cpp)
add_executable(test_gyroaverage test_gyroaverage.cpp)
add_executable(compute_gyro_terms compute_gyro_terms.cpp)

target_link_libraries(test_gyroaverage OpenMP::OpenMP_CXX)
target_link_libraries(compute_gyro_terms OpenMP::OpenMP_CXX)
