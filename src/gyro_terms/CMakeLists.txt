add_library(gyro_terms INTERFACE)

target_include_directories(gyro_terms
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(gyro_terms
    INTERFACE
        utils
        physical_quantities
)
