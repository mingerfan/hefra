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

include(cmake/PythonBindings.cmake)
hefra_add_python_bindings()

# No debug info or LTO bitcode; keep object files ready for section GC.
set_property(TARGET hefraCompiler PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(hefraCompiler PRIVATE -g0 -ffunction-sections -fdata-sections)
endif()
