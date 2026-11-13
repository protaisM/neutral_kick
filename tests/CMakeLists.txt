add_executable(test_distr_fct test_distr_fct.cpp)
add_executable(test_cross_section test_cross_section.cpp)
add_executable(cx_check cx_check.cpp)
add_executable(iz_check iz_check.cpp)
add_executable(test_GN test_G_N.cpp)
add_executable(test_norm test_norm.cpp)
add_executable(test_iz_fluid test_iz_fluid.cpp)
add_executable(test_dressing test_dressing.cpp)
add_executable(test_vperp_computation test_vperp_computation.cpp)
add_executable(test_wperp_convergence test_wperp_convergence.cpp)
add_executable(test_vperp_convergence test_vperp_convergence.cpp)

set(tests test_distr_fct test_cross_section
          cx_check iz_check
          test_GN test_norm
          test_iz_fluid test_dressing
          test_vperp_computation test_wperp_convergence
          test_vperp_convergence)

set(src data physical_quantities
        fluid_terms gyro_terms)

foreach(test IN LISTS tests)
    target_link_libraries(${test}
        PUBLIC
            ${src})
endforeach()
# target_link_libraries(test_distr_fct
#     PUBLIC
#         data)
#
# target_link_libraries(test_cross_section
#     PUBLIC
#         physical_quantities
#         data
#         fluid_terms)
#
# target_link_libraries(cx_check
#     PUBLIC
#         physical_quantities
#         data
#         gyro_terms)
#
# target_link_libraries(iz_check
#     PUBLIC
#         physical_quantities
#         data
#         gyro_terms
#         fluid_terms)
#
# target_link_libraries(test_GN
#     PUBLIC
#         physical_quantities
#         data
#         gyro_terms)
#
# target_link_libraries(test_norm
#     PUBLIC
#         physical_quantities
#         data
#         gyro_terms)
#
# target_link_libraries(test_iz_fluid
#     PUBLIC
#         physical_quantities
#         data
#         gyro_terms
#         fluid_terms)
#
# target_link_libraries(test_dressing
#     PUBLIC
#         data
#         fluid_terms)

add_test(NAME DistrFctTest COMMAND test_distr_fct)
add_test(NAME CrossSectionsTest COMMAND test_cross_section)
add_test(NAME CXTest COMMAND cx_check)
add_test(NAME IzTest COMMAND iz_check)
add_test(NAME GNTest COMMAND test_GN)
add_test(NAME NormTest COMMAND test_norm)
add_test(NAME IzFluidTest COMMAND test_iz_fluid)
add_test(NAME DressingTest COMMAND test_dressing)
add_test(NAME VperpCompTest COMMAND test_vperp_computation)
add_test(NAME WperpConvTest COMMAND test_wperp_convergence)
add_test(NAME VperpConvTest COMMAND test_vperp_convergence)
