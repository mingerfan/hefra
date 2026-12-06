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
find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
set(HEFRA_PROFILE default CACHE STRING "Hefra build profile")
set(ENV{HEFRA_PROFILE} "${HEFRA_PROFILE}") # also used by hefra.generate
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/python-core/profiles.py")
if(NOT HEFRA_PROFILE STREQUAL "default")
  # Direct preset invocations and build.py must consume the same ready tree.
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "from pathlib import Path; from hefra.dependencies import require_ready; print(require_ready(Path.cwd()).llvm_build)"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE llvm_build
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  if(DEFINED HEFRA_PROFILE_TREE AND NOT HEFRA_PROFILE_TREE STREQUAL llvm_build)
    message(FATAL_ERROR "Profile identity changed. Use a fresh Hefra build directory (-B).")
  endif()
  set(HEFRA_PROFILE_TREE "${llvm_build}" CACHE INTERNAL "Resolved LLVM profile tree")
  set(MLIR_DIR "${llvm_build}/lib/cmake/mlir")
  set(LLVM_DIR "${llvm_build}/lib/cmake/llvm")
endif()
find_package(MLIR REQUIRED CONFIG)
include(cmake/Components.cmake)
if(NOT HEFRA_PROFILE STREQUAL "default")
  list(APPEND HEFRA_MLIR_TARGETS "LLVM${LLVM_NATIVE_ARCH}CodeGen")
endif()
foreach(target IN LISTS HEFRA_MLIR_TARGETS)
  if(NOT TARGET "${target}")
    message(FATAL_ERROR "The selected MLIR package does not provide ${target}")
  endif()
endforeach()

add_library(hefraCompiler STATIC
  src/Dialect/Registration.cpp
  src/Transforms/Passes.cpp)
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

include(cmake/AddHefraDialect.cmake)
include(cmake/PythonBindings.cmake)
hefra_add_python_bindings()

# No debug info or LTO bitcode; keep object files ready for section GC.
set_property(TARGET hefraCompiler PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(hefraCompiler PRIVATE -g0 -ffunction-sections -fdata-sections)
endif()
