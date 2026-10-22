add_executable(compute_gyro_iz compute_gyro_iz.cpp)
add_executable(scan_gyro_iz scan_gyro_iz.cpp)
add_executable(compute_G_N compute_G_N.cpp)
add_executable(compute_gyro_cx compute_gyro_cx.cpp)
add_executable(compare_iz_fluid compare_iz_fluid.cpp)
add_executable(compare_cx_fluid compare_cx_fluid.cpp)
add_executable(scan_neutrals scan_neutrals.cpp)
add_executable(time_evolution time_evolution.cpp)

find_package(OpenMP)

set(GYRO_TERMS_LIBS
    OpenMP::OpenMP_CXX
    utils
    gyro_terms)

set(FLUID_COMPARE_LIBS
    ${GYRO_TERMS_LIBS}
    fluid_terms)

target_link_libraries(compute_gyro_iz PUBLIC ${FLUID_COMPARE_LIBS})
target_link_libraries(scan_gyro_iz PUBLIC ${FLUID_COMPARE_LIBS})
target_link_libraries(compute_G_N PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(compute_gyro_cx PUBLIC ${GYRO_TERMS_LIBS})
target_link_libraries(compare_iz_fluid PUBLIC ${FLUID_COMPARE_LIBS})
target_link_libraries(compare_cx_fluid PUBLIC ${FLUID_COMPARE_LIBS})
target_link_libraries(scan_neutrals PUBLIC ${FLUID_COMPARE_LIBS})
target_link_libraries(time_evolution PUBLIC ${FLUID_COMPARE_LIBS})

set_target_properties(
    compute_gyro_iz
    scan_gyro_iz
    compute_G_N
    compute_gyro_cx
    compare_iz_fluid
    compare_cx_fluid
    scan_neutrals
    time_evolution
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
