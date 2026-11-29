cmake_minimum_required(VERSION 3.25)
project(hefra LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use an out-of-source build: cmake --preset release")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE MinSizeRel CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_EXTENSIONS OFF)

# MLIRConfig resolves the matching LLVM package from the local build.
find_package(MLIR REQUIRED CONFIG)
find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
include(cmake/Components.cmake)
foreach(target IN LISTS HEFRA_MLIR_TARGETS)
  if(NOT TARGET "${target}")
    message(FATAL_ERROR "The selected MLIR package does not provide ${target}")
  endif()
endforeach()

add_library(hefraCompiler STATIC
  src/IR/Context.cpp
  src/IR/Module.cpp
  src/Dialect/Registration.cpp
  src/Transforms/Passes.cpp
  src/Transforms/PassPipeline.cpp
  src/Examples/HelloIR.cpp)
set_target_properties(hefraCompiler PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(hefraCompiler PUBLIC cxx_std_17)
target_include_directories(hefraCompiler PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${HEFRA_COMPONENT_OUTPUT_DIR}")
target_include_directories(hefraCompiler SYSTEM PUBLIC ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
separate_arguments(_llvm_definitions NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_options(hefraCompiler PUBLIC ${_llvm_definitions})
target_link_libraries(hefraCompiler PUBLIC ${HEFRA_MLIR_TARGETS})
if(NOT LLVM_ENABLE_RTTI)
  if(MSVC)
    target_compile_options(hefraCompiler PUBLIC /GR-)
  else()
    target_compile_options(hefraCompiler PUBLIC -fno-rtti)
  endif()
endif()

add_executable(hefra examples/hello.cpp)
target_link_libraries(hefra PRIVATE hefraCompiler)

# Bindings are an adapter; the core still has no Python dependency.
Python3_add_library(_native MODULE WITH_SOABI src/Bindings/NativeModule.cpp)
target_link_libraries(_native PRIVATE hefraCompiler)
set_target_properties(_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/python/hefra"
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/python/hefra")

# No debug info or LTO bitcode; discard unused sections in the final binaries.
set_property(TARGET hefraCompiler hefra _native PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(hefraCompiler PRIVATE -g0 -ffunction-sections -fdata-sections)
  foreach(target IN ITEMS hefra _native)
    target_compile_options(${target} PRIVATE -g0 -ffunction-sections -fdata-sections)
    if(APPLE)
      target_link_options(${target} PRIVATE "LINKER:-S" "LINKER:-dead_strip")
    elseif(UNIX)
      target_link_options(${target} PRIVATE "LINKER:--strip-debug" "LINKER:--gc-sections")
    endif()
  endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(hefra-core-tests tests/cpp/CoreTest.cpp)
  target_link_libraries(hefra-core-tests PRIVATE hefraCompiler)
  add_test(NAME hefra.core COMMAND hefra-core-tests)
  add_test(NAME hefra.demo COMMAND hefra)
endif()
