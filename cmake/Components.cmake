# Python descriptions are the only maintained component list. Both generated
# outputs use Jinja2; CMake never parses a component JSON file or assembles C++.
set(_hefra_package "${PROJECT_SOURCE_DIR}/python/hefra")
file(GLOB_RECURSE _component_inputs CONFIGURE_DEPENDS
  "${_hefra_package}/components/*.py"
  "${_hefra_package}/templates/*.j2")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_component_inputs}
  "${_hefra_package}/component_spec.py"
  "${_hefra_package}/generate.py")

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/python"
          "${Python3_EXECUTABLE}" -m hefra.generate
          --output-dir "${PROJECT_BINARY_DIR}/generated"
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMAND_ERROR_IS_FATAL ANY)
include("${PROJECT_BINARY_DIR}/generated/components.cmake")
