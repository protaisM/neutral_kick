cmake_minimum_required(VERSION 3.10)
project(gyrokinetic_terms)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# find_package(OpenMP REQUIRED)

add_compile_options(-Wall -Wpedantic -Wextra -g -march=native -fsanitize=address)

add_compile_options(-O3)
add_link_options(-fsanitize=address)
# add_compile_options(-O0)

option(DEBUG "Enable debug options" OFF)
if(DEBUG)
    add_compile_options(
        -fsanitize=address,undefined
        -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

option(COVERAGE "Enable code coverage" OFF)
if(COVERAGE)
    add_compile_options(--coverage)
    add_link_options(--coverage)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(src)
add_subdirectory(computations)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
