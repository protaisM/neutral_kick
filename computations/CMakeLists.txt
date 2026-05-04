add_executable(compute_gyro_terms compute_gyro_terms.cpp)

target_link_libraries(compute_gyro_terms
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
)

set_target_properties(compute_gyro_terms
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)
