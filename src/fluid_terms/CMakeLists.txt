add_library(fluid_terms INTERFACE)

target_include_directories(fluid_terms
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(fluid_terms
    INTERFACE
        utils
        physical_quantities
)
