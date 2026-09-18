add_executable(compute_gyro_iz compute_gyro_iz.cpp)
add_executable(scan_gyro_iz scan_gyro_iz.cpp)
add_executable(compute_gyro_iz_input compute_gyro_iz_input.cpp)
add_executable(compute_G_N compute_G_N.cpp)
add_executable(compute_gyro_CX compute_gyro_CX.cpp)
add_executable(compare_iz_fluid compare_iz_fluid.cpp)
add_executable(compare_cx_fluid compare_cx_fluid.cpp)

set(GYRO_TERMS_LIBS
    OpenMP::OpenMP_CXX
    data
    gyro_terms)

set(FLUID_COMPARE_LIBS
    ${GYRO_TERMS_LIBS}
    fluid_terms)

target_link_libraries(compute_gyro_iz PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(scan_gyro_iz PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(compute_gyro_iz_input PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(compute_G_N PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(compute_gyro_CX PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(compare_iz_fluid PUBLIC ${FLUID_COMPARE_LIBS})
target_link_libraries(compare_cx_fluid PUBLIC ${FLUID_COMPARE_LIBS})

set_target_properties(
    compute_gyro_iz
    scan_gyro_iz
    compute_gyro_iz_input
    compute_G_N
    compute_gyro_CX
    compare_iz_fluid
    compare_cx_fluid
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
