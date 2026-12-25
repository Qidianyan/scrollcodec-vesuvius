cmake_minimum_required(VERSION 3.20)
project(scrollcodec VERSION 2.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SCROLLCODEC_IS_TOP_LEVEL ON)
else()
    set(SCROLLCODEC_IS_TOP_LEVEL OFF)
endif()

option(SCROLLCODEC_BUILD_TESTS "Build ScrollCodec C++ unit & fuzz tests" ${SCROLLCODEC_IS_TOP_LEVEL})
option(SCROLLCODEC_BUILD_CLI "Build ScrollCodec benchmark & CLI tool" ${SCROLLCODEC_IS_TOP_LEVEL})
option(SCROLLCODEC_ENABLE_SANITIZERS "Enable ASan + UBSan for test builds" OFF)
option(SCROLLCODEC_NATIVE_ARCH "Enable host SIMD ISA flags (-march=native / -mcpu=native)" ON)

set(SCROLLCODEC_OPT_FLAGS -O3)
if(SCROLLCODEC_NATIVE_ARCH AND NOT SCROLLCODEC_ENABLE_SANITIZERS)
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        list(APPEND SCROLLCODEC_OPT_FLAGS -mcpu=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        list(APPEND SCROLLCODEC_OPT_FLAGS -march=native)
    endif()
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(ZSTD REQUIRED libzstd)
find_package(Threads REQUIRED)

# Shared C ABI library (zero global mutable state, thread-safe, MIT license)
add_library(scrollcodec_shared SHARED src/c_api.cpp)
set_target_properties(scrollcodec_shared PROPERTIES
    OUTPUT_NAME "scrollcodec"
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(scrollcodec_shared PRIVATE SCROLLCODEC_BUILDING_SHARED=1)
target_include_directories(scrollcodec_shared
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${ZSTD_INCLUDE_DIRS}
)
target_link_directories(scrollcodec_shared PUBLIC ${ZSTD_LIBRARY_DIRS})
target_link_libraries(scrollcodec_shared PRIVATE Threads::Threads ${ZSTD_LIBRARIES} m)
target_compile_options(scrollcodec_shared PRIVATE ${SCROLLCODEC_OPT_FLAGS} -Wall -Wextra)

# Static C ABI library for direct CMake embedding (e.g., VC3D add_subdirectory)
add_library(scrollcodec_static STATIC src/c_api.cpp)
set_target_properties(scrollcodec_static PROPERTIES OUTPUT_NAME "scrollcodec_static")
target_compile_definitions(scrollcodec_static PUBLIC SCROLLCODEC_STATIC=1)
target_include_directories(scrollcodec_static
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${ZSTD_INCLUDE_DIRS}
)
target_link_directories(scrollcodec_static PUBLIC ${ZSTD_LIBRARY_DIRS})
target_link_libraries(scrollcodec_static PUBLIC Threads::Threads ${ZSTD_LIBRARIES} m)
target_compile_options(scrollcodec_static PRIVATE ${SCROLLCODEC_OPT_FLAGS} -Wall -Wextra)

if(SCROLLCODEC_BUILD_CLI)
    add_library(volcomp_ref STATIC src/volcomp_wrapper.c)
    target_compile_options(volcomp_ref PRIVATE ${SCROLLCODEC_OPT_FLAGS} -std=c23 -Wno-unused-function)

    add_executable(scrollcodec src/main.cpp)
    target_include_directories(scrollcodec PRIVATE include ${ZSTD_INCLUDE_DIRS})
    target_link_directories(scrollcodec PRIVATE ${ZSTD_LIBRARY_DIRS})
    target_link_libraries(scrollcodec PRIVATE volcomp_ref Threads::Threads ${ZSTD_LIBRARIES} m)
    target_compile_options(scrollcodec PRIVATE ${SCROLLCODEC_OPT_FLAGS} -Wall -Wextra)
endif()

if(SCROLLCODEC_BUILD_TESTS)
    enable_testing()
    add_executable(scrollcodec_tests tests/test_scrollcodec_cpp.cpp)
    target_include_directories(scrollcodec_tests PRIVATE include ${ZSTD_INCLUDE_DIRS})
    target_link_directories(scrollcodec_tests PRIVATE ${ZSTD_LIBRARY_DIRS})
    target_link_libraries(scrollcodec_tests PRIVATE scrollcodec_shared Threads::Threads ${ZSTD_LIBRARIES} m)
    target_compile_options(scrollcodec_tests PRIVATE -O2 -Wall -Wextra)
    add_test(NAME scrollcodec_cpp_tests COMMAND scrollcodec_tests)

    add_executable(test_vc3d_shim
        integrations/vc3d/test_vc3d_shim.cpp
        integrations/vc3d/utils/src/scrollcodec_codec.cpp
    )
    target_include_directories(test_vc3d_shim PRIVATE include integrations/vc3d/utils/include)
    target_link_libraries(test_vc3d_shim PRIVATE scrollcodec_shared m)
    target_compile_options(test_vc3d_shim PRIVATE -O2 -Wall -Wextra)
    add_test(NAME scrollcodec_vc3d_shim COMMAND test_vc3d_shim)

    if(SCROLLCODEC_ENABLE_SANITIZERS)
        foreach(tgt scrollcodec_shared scrollcodec_tests test_vc3d_shim)
            target_compile_options(${tgt} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${tgt} PRIVATE -fsanitize=address,undefined)
        endforeach()
    endif()
endif()

install(TARGETS scrollcodec_shared scrollcodec_static
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)
install(FILES include/scrollcodec_c.h DESTINATION include)
install(DIRECTORY include/scrollcodec DESTINATION include)
