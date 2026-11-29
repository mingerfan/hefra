# The Python component descriptions select upstream targets and C++ entries.
set(HEFRA_DIALECTS "" CACHE STRING "Comma-separated dialect names; empty = all, none = disable all")
set(HEFRA_PASSES "" CACHE STRING "Comma-separated pass names; empty = all, none = disable all")

set(_hefra_package "${PROJECT_SOURCE_DIR}/python/hefra")
file(GLOB_RECURSE _hefra_component_inputs CONFIGURE_DEPENDS
  "${_hefra_package}/components/*.py"
  "${_hefra_package}/templates/*.j2")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_hefra_component_inputs}
  "${_hefra_package}/component_spec.py"
  "${_hefra_package}/generate.py")

set(HEFRA_COMPONENT_OUTPUT_DIR "${PROJECT_BINARY_DIR}/generated")
set(_hefra_selection)
if(NOT "${HEFRA_DIALECTS}" STREQUAL "")
  list(APPEND _hefra_selection "--dialects=${HEFRA_DIALECTS}")
endif()
if(NOT "${HEFRA_PASSES}" STREQUAL "")
  list(APPEND _hefra_selection "--passes=${HEFRA_PASSES}")
endif()
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/python"
          "${Python3_EXECUTABLE}" -B -m hefra.generate
          --output-dir "${HEFRA_COMPONENT_OUTPUT_DIR}" ${_hefra_selection}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMAND_ERROR_IS_FATAL ANY)
include("${HEFRA_COMPONENT_OUTPUT_DIR}/components.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${HEFRA_COMPONENT_OUTPUT_DIR}/DialectRegistration.inc"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/PassRegistration.inc")
