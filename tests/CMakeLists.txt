add_executable(test_distr_fct test_distr_fct.cpp)
add_executable(test_gyroaverage test_gyroaverage.cpp)

target_link_libraries(test_gyroaverage
    PUBLIC
        OpenMP::OpenMP_CXX
        data
        gyro_terms
        physical_quantities
    )

target_link_libraries(test_distr_fct
    PUBLIC
        data
    )
