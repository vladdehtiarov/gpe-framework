idf_component_register(
    SRCS "main.c"
         "../../common/bench.c"
         "../../../c/gpe_core.c"
         "../../../c/gpe_shap.c"
         "../../../c/gpe_axp.c"
    INCLUDE_DIRS "../../common" "../../../c" "../../generated" "${CMAKE_BINARY_DIR}/info"
    PRIV_REQUIRES esp_timer esp_hw_support)

# The deepest tree to be explained; it sizes rules and stacks. 16 covers depth <= 16.
target_compile_definitions(${COMPONENT_LIB} PRIVATE GPE_MAX_DEPTH=16)
# The flags of the measurement: the build log prints them, the README states them.
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wall -Wextra)
