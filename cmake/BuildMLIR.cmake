cmake_minimum_required(VERSION 3.25)
if(NOT DEFINED LLVM_BUILD_DIR OR NOT DEFINED HEFRA_BUILD_DIR OR
   NOT "${JOBS}" MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "Set LLVM_BUILD_DIR, HEFRA_BUILD_DIR and a positive JOBS value")
endif()

# Consume the exact same selection that Hefra's configuration will link.
include("${HEFRA_BUILD_DIR}/generated/python-targets.cmake")
if(NOT HEFRA_PYTHON_MLIR_TARGETS)
  message(FATAL_ERROR "No MLIR targets selected; configure Hefra first")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${LLVM_BUILD_DIR}"
          --parallel "${JOBS}" --target ${HEFRA_PYTHON_MLIR_TARGETS}
  COMMAND_ERROR_IS_FATAL ANY)
