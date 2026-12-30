add_library(longtts SHARED src/main/cpp/longtts_jni.cpp)
target_compile_features(longtts PRIVATE cxx_std_17)
target_link_libraries(longtts PRIVATE longtts_core)

set(exports "${CMAKE_CURRENT_SOURCE_DIR}/src/main/cpp/longtts.map")
set_property(TARGET longtts APPEND PROPERTY LINK_DEPENDS "${exports}")
target_link_options(longtts PRIVATE
    "-Wl,--version-script=${exports}"
    "-Wl,-z,max-page-size=16384"
)
install(TARGETS longtts LIBRARY DESTINATION "jni/${ANDROID_ABI}" COMPONENT longtts_aar)
