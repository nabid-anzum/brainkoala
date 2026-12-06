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

find_package(Threads REQUIRED)

target_sources(brainkoala_core PRIVATE
    src/core/memory.cpp
    src/core/tensor.cpp
)

target_link_libraries(
    brainkoala_core PUBLIC Threads::Threads
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_memory_tests
        tests/memory_tests.cpp
    )

    target_link_libraries(
        brainkoala_memory_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_memory_tests)

    foreach(case shape budget move backend concurrency)
        add_test(
            NAME memory.${case}
            COMMAND brainkoala_memory_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/ops.cpp
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_ops_tests
        tests/ops_tests.cpp
    )

    target_link_libraries(
        brainkoala_ops_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_ops_tests)

    foreach(case add rms silu gate softmax rope guards)
        add_test(
            NAME ops.${case}
            COMMAND brainkoala_ops_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/attention.cpp
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_attention_tests
        tests/attention_tests.cpp
    )

    target_link_libraries(
        brainkoala_attention_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_attention_tests)

    foreach(case causal grouped numeric incremental restore guards budget isolation)
        add_test(
            NAME attention.${case}
            COMMAND brainkoala_attention_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/decoder.cpp
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_decoder_tests
        tests/decoder_tests.cpp
    )

    target_link_libraries(
        brainkoala_decoder_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_decoder_tests)

    foreach(case linear reference incremental rollback guards memory isolation)
        add_test(
            NAME decoder.${case}
            COMMAND brainkoala_decoder_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/model.cpp
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_model_tests
        tests/model_tests.cpp
    )

    target_link_libraries(
        brainkoala_model_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_model_tests)

    foreach(case reference untied incremental partition rollback replay guards memory isolation)
        add_test(
            NAME model.${case}
            COMMAND brainkoala_model_tests ${case}
        )
    endforeach()
endif()

file(SHA256
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann/json.hpp"
    BK_JSON_SHA256
)

if(NOT BK_JSON_SHA256 STREQUAL
    "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63"
)
    message(FATAL_ERROR "Pinned JSON dependency mismatch")
endif()

target_sources(brainkoala_core PRIVATE
    src/core/safetensors.cpp
)

target_include_directories(brainkoala_core SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann"
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_safetensors_tests
        tests/safetensors_tests.cpp
    )

    target_link_libraries(
        brainkoala_safetensors_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_safetensors_tests)

    foreach(case formats numeric header json schema ranges selective budget)
        add_test(
            NAME safetensors.${case}
            COMMAND brainkoala_safetensors_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/model_loader.cpp
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_model_loader_tests
        tests/model_loader_tests.cpp
    )

    target_link_libraries(
        brainkoala_model_loader_tests PRIVATE
        brainkoala_core
    )

    target_include_directories(
        brainkoala_model_loader_tests SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann"
    )

    bk_strict_warnings(brainkoala_model_loader_tests)

    foreach(case config guards inventory load partition budget)
        add_test(
            NAME loader.${case}
            COMMAND brainkoala_model_loader_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/generation.cpp
    src/core/sampler.cpp
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_generation_tests
        tests/generation_tests.cpp
    )

    target_link_libraries(
        brainkoala_generation_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_generation_tests)

    foreach(case greedy sampling guards limits cancellation rollback isolation memory)
        add_test(
            NAME generation.${case}
            COMMAND brainkoala_generation_tests ${case}
        )
    endforeach()
endif()

target_sources(brainkoala_core PRIVATE
    src/core/tokenizer.cpp
)

target_include_directories(brainkoala_core SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_tokenizer_tests
        tests/tokenizer_tests.cpp
    )

    target_link_libraries(
        brainkoala_tokenizer_tests PRIVATE
        brainkoala_core
    )

    target_include_directories(
        brainkoala_tokenizer_tests SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )

    bk_strict_warnings(brainkoala_tokenizer_tests)

    foreach(case bpe guards chat)
        add_test(
            NAME tokenizer.${case}
            COMMAND brainkoala_tokenizer_tests
                ${case}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
        )
    endforeach()
endif()

# Portable projection execution uses the standard
# library threading facilities, not a GPU runtime.

find_package(Threads REQUIRED)

target_link_libraries(
    brainkoala_core PRIVATE Threads::Threads
)

if(BUILD_TESTING)
    add_executable(
        brainkoala_projection_tests
        tests/projection_tests.cpp
    )

    target_link_libraries(
        brainkoala_projection_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_projection_tests)

    add_test(
        NAME projection.blocked
        COMMAND brainkoala_projection_tests blocked
    )

    add_test(
        NAME projection.parallel
        COMMAND brainkoala_projection_tests parallel
    )
endif()

# Distributed execution wire-format library.

add_library(brainkoala_protocol STATIC
    src/protocol/frame.cpp
)

target_include_directories(brainkoala_protocol PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(brainkoala_protocol PUBLIC
    brainkoala_core
)

bk_strict_warnings(brainkoala_protocol)

if(BUILD_TESTING)
    add_executable(
        brainkoala_protocol_tests
        tests/protocol_tests.cpp
    )

    target_link_libraries(
        brainkoala_protocol_tests PRIVATE
        brainkoala_protocol
    )

    bk_strict_warnings(brainkoala_protocol_tests)

    foreach(case
        wire tokens tensors fragmentation
        invalid-header invalid-payload binding budget
    )
        add_test(
            NAME protocol.${case}
            COMMAND brainkoala_protocol_tests ${case}
        )
    endforeach()
endif()

# Optional authenticated transport foundation.
# Default builds do not depend on OpenSSL.

option(
    BRAINKOALA_ENABLE_TLS
    "Build authenticated TLS transport"
    OFF
)

if(BRAINKOALA_ENABLE_TLS)

    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR
            "Initial TLS socket backend requires Linux"
        )
    endif()

    find_package(
        OpenSSL 3.5.10 EXACT MODULE REQUIRED
        COMPONENTS SSL Crypto
    )

    find_package(Threads REQUIRED)

    add_library(brainkoala_transport STATIC
        src/transport/tls.cpp
    )

    target_include_directories(
        brainkoala_transport PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    target_link_libraries(
        brainkoala_transport
        PUBLIC brainkoala_protocol
        PRIVATE
            OpenSSL::SSL
            OpenSSL::Crypto
            Threads::Threads
    )

    bk_strict_warnings(brainkoala_transport)

    if(BUILD_TESTING)

        set(
            BRAINKOALA_OPENSSL_PROGRAM ""
            CACHE FILEPATH
            "Verified OpenSSL CLI for TLS test fixtures"
        )

        if(NOT EXISTS "${BRAINKOALA_OPENSSL_PROGRAM}")
            message(FATAL_ERROR
                "Explicit verified OpenSSL CLI required"
            )
        endif()

        add_executable(
            brainkoala_transport_tests
            tests/transport_tests.cpp
        )

        target_link_libraries(
            brainkoala_transport_tests
            PRIVATE brainkoala_transport Threads::Threads
        )

        bk_strict_warnings(
            brainkoala_transport_tests
        )

        add_test(
            NAME transport.tcp
            COMMAND bash
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_tls_tests.sh
                $<TARGET_FILE:brainkoala_transport_tests>
                "${BRAINKOALA_OPENSSL_PROGRAM}"
        )

        set_tests_properties(
            transport.tcp PROPERTIES TIMEOUT 90
        )

    endif()
endif()

# Portable assignment lifecycle. The initial private
# executables use the Linux TLS transport backend.

if(BUILD_TESTING)

    add_executable(
        brainkoala_assignment_tests
        tests/assignment_tests.cpp
    )

    target_link_libraries(
        brainkoala_assignment_tests PRIVATE
        brainkoala_protocol
    )

    bk_strict_warnings(brainkoala_assignment_tests)

    add_test(
        NAME distributed.assignment
        COMMAND brainkoala_assignment_tests
    )

endif()

if(BRAINKOALA_ENABLE_TLS)

    add_executable(
        bk_partition_worker
        src/distributed/partition_worker.cpp
    )

    target_link_libraries(
        bk_partition_worker PRIVATE
        brainkoala_transport
    )

    bk_strict_warnings(bk_partition_worker)

    add_executable(
        bk_partition_controller
        src/distributed/partition_controller.cpp
    )

    target_link_libraries(
        bk_partition_controller PRIVATE
        brainkoala_transport
    )

    bk_strict_warnings(bk_partition_controller)

endif()

if(BRAINKOALA_ENABLE_TLS)

    add_executable(
        bk_chat_controller
        src/distributed/chat_controller.cpp
    )

    target_link_libraries(
        bk_chat_controller PRIVATE
        brainkoala_transport
        brainkoala_core
        OpenSSL::Crypto
    )

    bk_strict_warnings(bk_chat_controller)

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_registration_tests
        tests/registration_tests.cpp
    )

    target_link_libraries(
        brainkoala_registration_tests PRIVATE
        brainkoala_protocol
    )

    bk_strict_warnings(brainkoala_registration_tests)

    add_test(
        NAME distributed.registration
        COMMAND brainkoala_registration_tests
    )

    if(BRAINKOALA_ENABLE_TLS)

        add_executable(
            bk_registration_negative
            tests/registration_negative.cpp
        )

        target_link_libraries(
            bk_registration_negative PRIVATE
            brainkoala_transport
        )

        bk_strict_warnings(bk_registration_negative)

    endif()
endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_lifecycle_tests
        tests/lifecycle_tests.cpp
    )

    target_link_libraries(
        brainkoala_lifecycle_tests PRIVATE
        brainkoala_protocol
    )

    bk_strict_warnings(brainkoala_lifecycle_tests)

    add_test(
        NAME distributed.lifecycle
        COMMAND brainkoala_lifecycle_tests
    )

    if(BRAINKOALA_ENABLE_TLS)

        add_executable(
            bk_lifecycle_faults
            tests/lifecycle_faults.cpp
        )

        target_link_libraries(
            bk_lifecycle_faults PRIVATE
            brainkoala_transport
            Threads::Threads
        )

        bk_strict_warnings(bk_lifecycle_faults)

    endif()
endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_recovery_tests
        tests/recovery_tests.cpp
    )

    target_link_libraries(
        brainkoala_recovery_tests PRIVATE
        brainkoala_protocol
    )

    bk_strict_warnings(brainkoala_recovery_tests)

    add_test(
        NAME distributed.recovery
        COMMAND brainkoala_recovery_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_admission_tests
        tests/admission_tests.cpp
    )

    target_link_libraries(
        brainkoala_admission_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_admission_tests)

    add_test(
        NAME distributed.admission
        COMMAND brainkoala_admission_tests
    )

endif()

if(BRAINKOALA_ENABLE_TLS AND BUILD_TESTING)

    add_executable(
        bk_concurrent_inference
        tests/concurrent_inference.cpp
    )

    target_link_libraries(
        bk_concurrent_inference PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(bk_concurrent_inference)

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_fleet_tests
        tests/fleet_tests.cpp
    )

    target_link_libraries(
        brainkoala_fleet_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_fleet_tests)

    add_test(
        NAME distributed.fleet
        COMMAND brainkoala_fleet_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_fleet_control_tests
        tests/fleet_control_tests.cpp
    )

    target_link_libraries(
        brainkoala_fleet_control_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_fleet_control_tests)

    add_test(
        NAME distributed.fleet-control
        COMMAND brainkoala_fleet_control_tests
    )

endif()

if(BRAINKOALA_ENABLE_TLS)

    add_executable(
        bk_fleet_worker
        src/distributed/fleet_worker.cpp
    )

    target_link_libraries(
        bk_fleet_worker PRIVATE
        brainkoala_transport
        Threads::Threads
    )

    bk_strict_warnings(bk_fleet_worker)

    if(BUILD_TESTING)

        add_executable(
            bk_fleet_fault_worker
            src/distributed/fleet_worker.cpp
        )

        target_compile_definitions(
            bk_fleet_fault_worker PRIVATE
            BRAINKOALA_FLEET_TEST_FAULTS=1
        )

        target_link_libraries(
            bk_fleet_fault_worker PRIVATE
            brainkoala_transport
            Threads::Threads
        )

        bk_strict_warnings(bk_fleet_fault_worker)

        add_executable(
            bk_fleet_connection_tests
            tests/fleet_connections.cpp
        )

        target_link_libraries(
            bk_fleet_connection_tests PRIVATE
            brainkoala_transport
            Threads::Threads
        )

        bk_strict_warnings(bk_fleet_connection_tests)

    endif()

endif()

if(BUILD_TESTING)

    add_test(
        NAME distributed.resident-partition
        COMMAND brainkoala_model_loader_tests resident
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_resident_wire_tests
        tests/resident_wire_tests.cpp
    )

    target_link_libraries(
        brainkoala_resident_wire_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_resident_wire_tests)

    add_test(
        NAME distributed.resident-wire
        COMMAND brainkoala_resident_wire_tests
    )

endif()

if(BRAINKOALA_ENABLE_TLS)

    add_executable(
        bk_resident_worker
        src/distributed/fleet_worker.cpp
    )

    target_compile_definitions(
        bk_resident_worker PRIVATE
        BRAINKOALA_RESIDENT_WORKER=1
    )

    target_link_libraries(
        bk_resident_worker PRIVATE
        brainkoala_transport
        brainkoala_core
        Threads::Threads
    )

    bk_strict_warnings(bk_resident_worker)

    if(BUILD_TESTING)

        add_executable(
            bk_resident_fleet_tests
            tests/resident_fleet.cpp
        )

        target_link_libraries(
            bk_resident_fleet_tests PRIVATE
            brainkoala_transport
            Threads::Threads
        )

        bk_strict_warnings(bk_resident_fleet_tests)

    endif()

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_resident_replay_tests
        tests/resident_replay_tests.cpp
    )

    target_link_libraries(
        brainkoala_resident_replay_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_resident_replay_tests)

    add_test(
        NAME distributed.resident-replay
        COMMAND brainkoala_resident_replay_tests
    )

endif()

if(BRAINKOALA_ENABLE_TLS AND BUILD_TESTING)

    add_executable(
        bk_resident_recovery_tests
        tests/resident_recovery.cpp
    )

    target_link_libraries(
        bk_resident_recovery_tests PRIVATE
        brainkoala_transport
        OpenSSL::Crypto
        Threads::Threads
    )

    bk_strict_warnings(bk_resident_recovery_tests)

endif()

if(BRAINKOALA_ENABLE_TLS AND BUILD_TESTING)

    add_executable(
        bk_resident_inflight_fault_worker
        src/distributed/fleet_worker.cpp
    )

    target_compile_definitions(
        bk_resident_inflight_fault_worker PRIVATE
        BRAINKOALA_RESIDENT_WORKER=1
        BRAINKOALA_RESIDENT_TEST_FAULTS=1
    )

    target_link_libraries(
        bk_resident_inflight_fault_worker PRIVATE
        brainkoala_transport
        brainkoala_core
        Threads::Threads
    )

    bk_strict_warnings(bk_resident_inflight_fault_worker)

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_resident_generation_tests
        tests/resident_generation_tests.cpp
    )

    target_link_libraries(
        brainkoala_resident_generation_tests PRIVATE
        brainkoala_core
    )

    bk_strict_warnings(brainkoala_resident_generation_tests)

    add_test(
        NAME distributed.resident-generation
        COMMAND brainkoala_resident_generation_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_placement_tests
        tests/placement_tests.cpp
    )

    target_link_libraries(
        brainkoala_placement_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_placement_tests)

    add_test(
        NAME distributed.placement
        COMMAND brainkoala_placement_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_link_probe_tests
        tests/link_probe_tests.cpp
    )

    target_link_libraries(
        brainkoala_link_probe_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_link_probe_tests)

    add_test(
        NAME distributed.link-probe
        COMMAND brainkoala_link_probe_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_calibration_wire_tests
        tests/calibration_wire_tests.cpp
    )

    target_link_libraries(
        brainkoala_calibration_wire_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_calibration_wire_tests)

    add_test(
        NAME distributed.calibration-wire
        COMMAND brainkoala_calibration_wire_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_measured_placement_tests
        tests/measured_placement_tests.cpp
    )

    target_link_libraries(
        brainkoala_measured_placement_tests PRIVATE
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_measured_placement_tests)

    add_test(
        NAME distributed.measured-placement
        COMMAND brainkoala_measured_placement_tests
    )

endif()

if(BUILD_TESTING)

    add_executable(
        brainkoala_execution_journal_tests
        tests/execution_journal_tests.cpp
    )

    target_link_libraries(
        brainkoala_execution_journal_tests PRIVATE
        brainkoala_core
        brainkoala_protocol
    )

    bk_strict_warnings(brainkoala_execution_journal_tests)

    foreach(case codec commit fencing isolation boundaries replay capacity
        binding-codec binding-route)

        add_test(
            NAME distributed.execution-journal.${case}
            COMMAND brainkoala_execution_journal_tests ${case}
        )

    endforeach()

endif()

# The first durable storage backend is Linux-specific.
# The portable execution journal remains available in
# default cross-platform builds without OpenSSL.

if(BRAINKOALA_ENABLE_TLS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")

    add_library(brainkoala_execution_store INTERFACE)

    target_link_libraries(
        brainkoala_execution_store INTERFACE
        brainkoala_core
        brainkoala_protocol
        OpenSSL::Crypto
    )

    if(BUILD_TESTING)

        add_executable(
            brainkoala_execution_store_tests
            tests/execution_store_tests.cpp
        )

        target_link_libraries(
            brainkoala_execution_store_tests PRIVATE
            brainkoala_execution_store
        )

        bk_strict_warnings(brainkoala_execution_store_tests)

        foreach(case reopen crash torn corruption locking paths limits)

            add_test(
                NAME distributed.execution-store.${case}
                COMMAND brainkoala_execution_store_tests ${case}
            )

            set_tests_properties(
                distributed.execution-store.${case}
                PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
                TIMEOUT 30
            )

        endforeach()

    endif()

endif()

if(BRAINKOALA_ENABLE_TLS AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BUILD_TESTING)

    add_executable(
        brainkoala_durable_fleet_tests
        tests/durable_fleet_tests.cpp
    )

    target_link_libraries(
        brainkoala_durable_fleet_tests PRIVATE
        brainkoala_execution_store
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_durable_fleet_tests)

    foreach(case group recovery promotion partial enrollment interleave codec
        binding-crash binding-partial)

        add_test(
            NAME distributed.durable-fleet.${case}
            COMMAND brainkoala_durable_fleet_tests ${case}
        )

        set_tests_properties(
            distributed.durable-fleet.${case}
            PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
            TIMEOUT 30
        )

    endforeach()

endif()


if(TARGET bk_fleet_connection_tests AND TARGET brainkoala_execution_store)
    target_link_libraries(
        bk_fleet_connection_tests PRIVATE
        brainkoala_execution_store
    )
endif()



# Portable durable resident envelope and lifecycle.
if(BUILD_TESTING)

    add_executable(
        brainkoala_bound_resident_wire_tests
        tests/bound_resident_wire_tests.cpp
    )

    target_link_libraries(
        brainkoala_bound_resident_wire_tests PRIVATE
        brainkoala_core
        brainkoala_protocol
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_bound_resident_wire_tests)

    add_test(
        NAME distributed.bound-resident-wire
        COMMAND brainkoala_bound_resident_wire_tests
    )

endif()

# Real exclusive Store and live Registry authorization.
if(TARGET brainkoala_execution_store AND BUILD_TESTING)

    add_executable(
        brainkoala_bound_authorization_tests
        tests/bound_authorization_tests.cpp
    )

    target_link_libraries(
        brainkoala_bound_authorization_tests PRIVATE
        brainkoala_execution_store
        Threads::Threads
    )

    bk_strict_warnings(brainkoala_bound_authorization_tests)

    add_test(
        NAME distributed.bound-authorization
        COMMAND brainkoala_bound_authorization_tests
    )

    set_tests_properties(
        distributed.bound-authorization PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        TIMEOUT 30
    )

endif()



# Linux-only private durable resident acceptance.
if(TARGET brainkoala_execution_store AND BUILD_TESTING)

    add_executable(
        bk_bound_resident_tests
        tests/bound_resident.cpp
    )

    target_link_libraries(
        bk_bound_resident_tests PRIVATE
        brainkoala_execution_store
        brainkoala_transport
        OpenSSL::Crypto
        Threads::Threads
    )

    bk_strict_warnings(bk_bound_resident_tests)

endif()
