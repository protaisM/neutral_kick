cmake_minimum_required(VERSION 3.10)
project(3D_Terms)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-Wall -Wpedantic -Wextra -g)
add_executable(distr_fct distr_fct.cc)
