cmake_minimum_required(VERSION 3.25)
project(hefra LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use an out-of-source build: cmake --preset release")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE MinSizeRel CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
# MLIRConfig resolves the matching LLVM package from the local build.
find_package(MLIR REQUIRED CONFIG)
include(cmake/Components.cmake)

Python3_add_library(_native MODULE WITH_SOABI src/hello.cpp)
target_include_directories(_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(_native SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
separate_arguments(_llvm_definitions NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_options(_native PRIVATE ${_llvm_definitions})
target_link_libraries(_native PRIVATE ${HEFRA_MLIR_TARGETS})
if(NOT LLVM_ENABLE_RTTI)
  if(MSVC)
    target_compile_options(_native PRIVATE /GR-)
  else()
    target_compile_options(_native PRIVATE -fno-rtti)
  endif()
endif()

# No debug info or LTO bitcode; discard unused sections in the final extension.
set_property(TARGET _native PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(_native PRIVATE -g0 -ffunction-sections -fdata-sections)
  if(APPLE)
    target_link_options(_native PRIVATE "LINKER:-S" "LINKER:-dead_strip")
  elseif(UNIX)
    target_link_options(_native PRIVATE "LINKER:--strip-debug" "LINKER:--gc-sections")
  endif()
endif()

set(_python_root "${CMAKE_CURRENT_BINARY_DIR}/python")
set_target_properties(_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${_python_root}/hefra"
  RUNTIME_OUTPUT_DIRECTORY "${_python_root}/hefra")

# The development launcher always imports the source Python package; do not copy
# it into the build tree, where an old copy could bypass the build checks.
file(REMOVE "${_python_root}/hefra/__init__.py" "${_python_root}/hefra/__main__.py")
enable_testing()
add_test(NAME hefra.tests
  COMMAND "${CMAKE_COMMAND}" -E env
          "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python"
          "HEFRA_TEST_NATIVE=1"
          "${Python3_EXECUTABLE}" -m unittest discover
          -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p "test_*.py")
