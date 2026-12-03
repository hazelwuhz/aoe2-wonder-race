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
)
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE AOE_ENGINE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT AOE_ENGINE_REVISION)
  set(AOE_ENGINE_REVISION "unknown")
endif()
set_source_files_properties(src/rl_train.cpp PROPERTIES COMPILE_DEFINITIONS AOE_ENGINE_REVISION="${AOE_ENGINE_REVISION}")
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

add_executable(scouting_eval EXCLUDE_FROM_ALL tools/scouting_eval.cpp)
target_link_libraries(scouting_eval PRIVATE aoe2live)
target_compile_options(scouting_eval PRIVATE -O2 -ffp-contract=off)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/wall_denial_eval.cpp")
  add_executable(wall_denial_eval EXCLUDE_FROM_ALL tools/wall_denial_eval.cpp)
  target_link_libraries(wall_denial_eval PRIVATE aoe2live)
  target_compile_options(wall_denial_eval PRIVATE -O2 -ffp-contract=off)
endif()

add_executable(aoe2selftest EXCLUDE_FROM_ALL src/selftest.cpp)
target_link_libraries(aoe2selftest PRIVATE aoe2live)
target_include_directories(aoe2selftest PRIVATE src)
target_compile_options(aoe2selftest PRIVATE -O2 -ffp-contract=off -Wall -Wno-unused-function)
