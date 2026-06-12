add_executable(test_distr_fct test_distr_fct.cpp)
add_executable(test_gyroaverage test_gyroaverage.cpp)
add_executable(test_cross_section test_cross_section.cpp)
add_executable(CX_check CX_check.cpp)

target_link_libraries(test_gyroaverage
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
        fluid_terms
        physical_quantities
    )

target_link_libraries(test_distr_fct
    PUBLIC
        data
    )

target_link_libraries(test_cross_section
    PUBLIC
        physical_quantities
        data
        fluid_terms
    )

target_link_libraries(CX_check
    PUBLIC
        physical_quantities
        data
        gyro_terms
    )
