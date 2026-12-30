add_library(longtts SHARED long_tts_napi.cpp)
target_link_libraries(longtts PRIVATE longtts_core libace_napi.z.so)
# The SDK's NAPI_MODULE macro records __FILE__ in the registration data.
target_compile_options(longtts PRIVATE "-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=")
set_target_properties(longtts PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
target_link_options(longtts PRIVATE "-Wl,--exclude-libs,ALL")
