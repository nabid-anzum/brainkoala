cmake_minimum_required(VERSION 3.20)

project(
    BrainKoala
    VERSION 0.0.1
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

add_library(brainkoala_core STATIC
    src/core/matrix.cpp
    src/core/cpu_backend.cpp
)

target_include_directories(
    brainkoala_core PUBLIC include
)

target_compile_features(
    brainkoala_core PUBLIC cxx_std_20
)

add_library(brainkoala_accounting STATIC
    src/accounting/credits.cpp
)

target_include_directories(
    brainkoala_accounting PUBLIC include
)

target_compile_features(
    brainkoala_accounting PUBLIC cxx_std_20
)

function(bk_strict_warnings target)
    if(MSVC)
        target_compile_options(
            ${target} PRIVATE
            /W4 /WX /permissive- /fp:precise
        )
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(
            ${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Werror
            -ffp-contract=off
        )
    endif()
endfunction()

bk_strict_warnings(brainkoala_core)
bk_strict_warnings(brainkoala_accounting)

if(BUILD_TESTING)
    add_executable(
        brainkoala_foundation_tests
        tests/foundation_tests.cpp
    )

    target_link_libraries(
        brainkoala_foundation_tests PRIVATE
        brainkoala_core
        brainkoala_accounting
    )

    bk_strict_warnings(brainkoala_foundation_tests)

    foreach(case matrix bounds backend credits tokens)
        add_test(
            NAME foundation.${case}
            COMMAND brainkoala_foundation_tests ${case}
        )
    endforeach()
endif()
