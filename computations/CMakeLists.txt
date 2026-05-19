add_executable(compute_gyro_terms compute_gyro_terms.cpp)
add_executable(compute_G_N compute_G_N.cpp)

target_link_libraries(compute_gyro_terms
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
)

target_link_libraries(compute_G_N
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
)

set_target_properties(compute_gyro_terms
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

set_target_properties(compute_G_N
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)
