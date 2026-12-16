cmake_minimum_required(VERSION 3.16)
project(aoe2sim LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(AOE2_REVISED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../aoe2_revised" CACHE PATH "aoe2_revised package with simulator data")
get_filename_component(AOE2_REVISED_DIR "${AOE2_REVISED_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
add_compile_definitions(AOE2_REVISED_DIR="${AOE2_REVISED_DIR}")
add_executable(aoe2sim
  src/main.cpp
  src/world.cpp
  src/named_maps.cpp
  src/engine.cpp
  src/engine_ai.cpp
  src/policy.cpp
  src/policy_grad.cpp
  src/rl_chapter.cpp
  src/online_ch9.cpp
  src/snapshot.cpp
  src/rl_train.cpp
  src/commands.cpp
  src/command_log.cpp
)
target_include_directories(aoe2sim PRIVATE src)
target_compile_options(aoe2sim PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function -Wno-unused-variable)
find_package(LAPACK QUIET)
if(LAPACK_FOUND)
  target_compile_definitions(aoe2sim PRIVATE AOE2_HAS_LAPACK=1)
  target_link_libraries(aoe2sim PRIVATE ${LAPACK_LIBRARIES})
else()
  message(STATUS "System LAPACK not found; building aoe2sim with in-tree dgesv_ fallback")
endif()

set(AOE2_ENGINE
  src/world.cpp
  src/named_maps.cpp
  src/engine.cpp
  src/engine_ai.cpp
  src/policy.cpp
  src/policy_grad.cpp
  src/rl_chapter.cpp
  src/online_ch9.cpp
  src/snapshot.cpp
  src/live_api.cpp
  src/commands.cpp
  src/command_log.cpp
)
add_library(aoe2live SHARED ${AOE2_ENGINE})
target_include_directories(aoe2live PUBLIC src)
target_compile_options(aoe2live PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function -Wno-unused-variable)

add_executable(aoe2view src/sdl_view.cpp)
target_link_libraries(aoe2view PRIVATE aoe2live z dl)
target_include_directories(aoe2view PRIVATE src)
target_compile_options(aoe2view PRIVATE -O2 -Wall -Wno-unused-function)
set_target_properties(aoe2view PROPERTIES BUILD_RPATH "$ORIGIN")

add_executable(policy_match EXCLUDE_FROM_ALL tools/policy_match.cpp)
target_link_libraries(policy_match PRIVATE aoe2live)
target_compile_options(policy_match PRIVATE -O2 -ffp-contract=off)

add_executable(map_belief_probe EXCLUDE_FROM_ALL tools/map_belief_probe.cpp)
target_link_libraries(map_belief_probe PRIVATE aoe2live)
target_compile_options(map_belief_probe PRIVATE -O2 -ffp-contract=off)

add_executable(rollout_probe EXCLUDE_FROM_ALL tools/rollout_probe.cpp)
target_link_libraries(rollout_probe PRIVATE aoe2live)
target_compile_options(rollout_probe PRIVATE -O2 -ffp-contract=off)

add_executable(leaf_action_probe EXCLUDE_FROM_ALL tools/leaf_action_probe.cpp)
target_link_libraries(leaf_action_probe PRIVATE aoe2live)
target_compile_options(leaf_action_probe PRIVATE -O2 -ffp-contract=off)

# Headless record and replay through the per-player command stream (issue #183).
execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                OUTPUT_VARIABLE AOE2_GIT_REV OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT AOE2_GIT_REV)
  set(AOE2_GIT_REV "unknown")
endif()
add_executable(aoe2replay tools/aoe2replay.cpp)
target_link_libraries(aoe2replay PRIVATE aoe2live)
target_include_directories(aoe2replay PRIVATE src)
target_compile_definitions(aoe2replay PRIVATE AOE2_ENGINE_VERSION="${AOE2_GIT_REV}")
target_compile_options(aoe2replay PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)

add_executable(aoe2host tools/aoe2host.cpp src/host.cpp)
target_link_libraries(aoe2host PRIVATE aoe2live)
target_include_directories(aoe2host PRIVATE src)
target_compile_definitions(aoe2host PRIVATE AOE2_ENGINE_VERSION="${AOE2_GIT_REV}")
target_compile_options(aoe2host PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)

add_executable(host_test EXCLUDE_FROM_ALL tests/host_test.cpp src/host.cpp)
target_link_libraries(host_test PRIVATE aoe2live pthread)
target_include_directories(host_test PRIVATE src)
target_compile_options(host_test PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)

add_executable(command_stream_test EXCLUDE_FROM_ALL tests/command_stream_test.cpp)
target_link_libraries(command_stream_test PRIVATE aoe2live)
target_include_directories(command_stream_test PRIVATE src)
target_compile_options(command_stream_test PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)

add_executable(scouting_eval EXCLUDE_FROM_ALL tools/scouting_eval.cpp)
target_link_libraries(scouting_eval PRIVATE aoe2live)
target_compile_options(scouting_eval PRIVATE -O2 -ffp-contract=off)

add_executable(aoe2selftest EXCLUDE_FROM_ALL src/selftest.cpp)
target_link_libraries(aoe2selftest PRIVATE aoe2live)
target_include_directories(aoe2selftest PRIVATE src)
target_compile_options(aoe2selftest PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)

add_executable(editor_belief_test EXCLUDE_FROM_ALL tests/editor_belief_test.cpp)
target_link_libraries(editor_belief_test PRIVATE aoe2live)
target_include_directories(editor_belief_test PRIVATE src)
target_compile_options(editor_belief_test PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)

add_executable(editor_belief_probe EXCLUDE_FROM_ALL tools/editor_belief_probe.cpp)
target_link_libraries(editor_belief_probe PRIVATE aoe2live)
target_include_directories(editor_belief_probe PRIVATE src)
target_compile_options(editor_belief_probe PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)


add_executable(checked_workers_test EXCLUDE_FROM_ALL src/checked_workers_test.cpp)
target_include_directories(checked_workers_test PRIVATE src)
