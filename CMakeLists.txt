cmake_minimum_required(VERSION 3.21)
project(keel_sparse VERSION 1.0.0 LANGUAGES CXX)

option(KEEL_SPARSE_NO_EXCEPTIONS_RTTI "Compile keel_sparse without C++ exceptions and RTTI" OFF)
option(KEEL_SPARSE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in keel_sparse" ${PROJECT_IS_TOP_LEVEL})
option(KEEL_SPARSE_BUILD_TESTS "Build keel_sparse unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    endif()
    if(KEEL_SPARSE_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    set(KEEL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        main
    )
    FetchContent_MakeAvailable(keel)
endif()

add_library(keel_sparse STATIC
    src/sparse_core.cpp
    src/sparse_ops.cpp
    src/sparse_amd.cpp
    src/sparse_chol.cpp
    src/sparse_lu_qr.cpp
    src/sparse_factor.cpp
    src/sparse_graph.cpp
    src/sparse_ilu.cpp
)
add_library(keel::sparse ALIAS keel_sparse)

target_link_libraries(keel_sparse
    PUBLIC keel::keel
)

target_compile_features(keel_sparse PUBLIC cxx_std_20)
set_target_properties(keel_sparse PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(keel_sparse PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X64")
        target_compile_options(keel_sparse PRIVATE /arch:AVX2 /fp:contract)
    endif()
    if(KEEL_SPARSE_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(keel_sparse PUBLIC /EHs-c- /GR-)
        target_compile_definitions(keel_sparse PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(KEEL_SPARSE_NO_EXCEPTIONS_RTTI)
        target_compile_options(keel_sparse PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(KEEL_SPARSE_BUILD_TESTS)
    enable_testing()
endif()

if(COMMAND keel_enforce_guidelines)
    keel_enforce_guidelines(keel_sparse
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/"
        HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
        SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
        STANDALONE_HEADERS ${KEEL_SPARSE_BUILD_TESTS}
        TEST_NAME test_guidelines_headers
        WARNINGS ON
        WARNINGS_AS_ERRORS ${KEEL_SPARSE_WARNINGS_AS_ERRORS}
    )
endif()

include(CMakePackageConfigHelpers)
install(TARGETS keel_sparse EXPORT keel_sparseTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/keel DESTINATION include)
install(EXPORT keel_sparseTargets
    FILE keel_sparseTargets.cmake
    NAMESPACE keel::
    DESTINATION lib/cmake/keel_sparse
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keel_sparseConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_sparseConfig.cmake"
    INSTALL_DESTINATION lib/cmake/keel_sparse
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/keel_sparseConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/keel_sparseConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_sparseConfigVersion.cmake"
    DESTINATION lib/cmake/keel_sparse
)

if(KEEL_SPARSE_BUILD_TESTS)
    add_executable(test_sparse tests/test_sparse.cpp)
    target_link_libraries(test_sparse PRIVATE keel::sparse)
    if(COMMAND keel_enforce_guidelines)
        keel_enforce_guidelines(test_sparse
            SCOPE ALL
            BAN_STL ON
            BAN_RAW_INTS ALL
            BAN_RAW_FLOATS ALL
            BAN_ARITHMETIC_STATIC_CAST ALL
            ALLOW_STDEXCEPT OFF
            ALLOWED_ANGLE_PREFIXES "keel/"
            WARNINGS ON
            WARNINGS_AS_ERRORS ${KEEL_SPARSE_WARNINGS_AS_ERRORS}
        )
    endif()
    add_test(NAME test_sparse COMMAND test_sparse)
endif()
