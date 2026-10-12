cmake_minimum_required(VERSION 3.10)
project(gyrokinetic_terms)

find_package(OpenMP REQUIRED)

add_compile_options(-fopenmp -Wall -Wpedantic -Wextra -g)
add_compile_options(-O3)
# add_compile_options(-O0)


set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(src)
add_subdirectory(computations)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
