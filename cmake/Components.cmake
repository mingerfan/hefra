# Python descriptions select upstream MLIR components and auto-discovered extensions.
set(HEFRA_DIALECTS "" CACHE STRING "Comma-separated dialect names; empty = all, none = disable all")
set(HEFRA_PASSES "" CACHE STRING "Comma-separated pass names; empty = all, none = disable all")
set(HEFRA_EXTENSIONS "" CACHE STRING "Comma-separated extension IDs; empty/hoisted = default-enabled layers, packaged = packaged layers, all = all, none = disable all")

set(_hefra_package "${PROJECT_SOURCE_DIR}/python-core")
file(GLOB_RECURSE _hefra_component_inputs CONFIGURE_DEPENDS
  "${_hefra_package}/_build/components/*.py"
  "${_hefra_package}/_build/templates/*.j2")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_hefra_component_inputs}
  "${_hefra_package}/component_spec.py"
  "${_hefra_package}/extension_spec.py"
  "${_hefra_package}/layers.py"
  "${_hefra_package}/_build/extensions.py"
  "${_hefra_package}/_build/check_extension.py"
  "${_hefra_package}/_build/generate.py"
  "${_hefra_package}/_native/cuda_image.py")

set(HEFRA_COMPONENT_OUTPUT_DIR "${PROJECT_BINARY_DIR}/generated")
set(_hefra_selection
  "--project-root=${PROJECT_SOURCE_DIR}")
if(HEFRA_ENABLE_PROFILER)
  list(APPEND _hefra_selection "--runtime-profiler")
endif()
if(NOT "${HEFRA_DIALECTS}" STREQUAL "")
  list(APPEND _hefra_selection "--dialects=${HEFRA_DIALECTS}")
endif()
if(NOT "${HEFRA_PASSES}" STREQUAL "")
  list(APPEND _hefra_selection "--passes=${HEFRA_PASSES}")
endif()
if(NOT "${HEFRA_EXTENSIONS}" STREQUAL "")
  list(APPEND _hefra_selection "--extensions=${HEFRA_EXTENSIONS}")
endif()
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -B -m hefra._build.generate
          --output-dir "${HEFRA_COMPONENT_OUTPUT_DIR}" ${_hefra_selection}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMAND_ERROR_IS_FATAL ANY)
include("${HEFRA_COMPONENT_OUTPUT_DIR}/components.cmake")
include("${HEFRA_COMPONENT_OUTPUT_DIR}/extensions-watch.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${HEFRA_COMPONENT_OUTPUT_DIR}/DialectRegistration.inc"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/PassRegistration.inc"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/extensions.cmake"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/extensions-watch.cmake"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/bundle_manifest.json")
