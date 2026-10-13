add_executable(test_distr_fct test_distr_fct.cpp)
add_executable(test_cross_section test_cross_section.cpp)
add_executable(cx_check cx_check.cpp)
add_executable(iz_check iz_check.cpp)

set(tests test_distr_fct test_cross_section cx_check iz_check)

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

target_link_libraries(cx_check
    PUBLIC
        physical_quantities
        data
        gyro_terms
    )

target_link_libraries(iz_check
    PUBLIC
        physical_quantities
        data
        gyro_terms
        fluid_terms
    )

add_test(NAME DistrFctTest COMMAND test_distr_fct)
add_test(NAME CrossSectionsTest COMMAND test_cross_section)
add_test(NAME CXTest COMMAND cx_check)
add_test(NAME IzTest COMMAND iz_check)
