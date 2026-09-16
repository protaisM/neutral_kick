add_executable(compute_gyro_iz compute_gyro_iz.cpp)
add_executable(compute_gyro_iz_input compute_gyro_iz_input.cpp)
add_executable(compute_G_N compute_G_N.cpp)
add_executable(compute_gyro_CX compute_gyro_CX.cpp)

add_executable(compare_iz_fluid compare_iz_fluid.cpp)
add_executable(compare_cx_fluid compare_cx_fluid.cpp)

target_link_libraries(compute_gyro_iz
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
)

target_link_libraries(compute_gyro_iz_input
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
)

target_link_libraries(compute_gyro_CX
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

target_link_libraries(compare_iz_fluid
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
        fluid_terms
)

target_link_libraries(compare_cx_fluid
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
        fluid_terms
)

set_target_properties(compute_gyro_iz
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

set_target_properties(compute_gyro_iz_input
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

set_target_properties(compute_gyro_CX
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

set_target_properties(compute_G_N
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

set_target_properties(compare_iz_fluid
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)

set_target_properties(compare_cx_fluid
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin
)
