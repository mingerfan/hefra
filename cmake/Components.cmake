# Python descriptions select upstream MLIR components and auto-discovered extensions.
set(HEFRA_DIALECTS "" CACHE STRING "Comma-separated dialect names; empty = all, none = disable all")
set(HEFRA_PASSES "" CACHE STRING "Comma-separated pass names; empty = all, none = disable all")
set(HEFRA_EXTENSIONS "" CACHE STRING "Comma-separated extension IDs; empty/hoisted = extensions/ only, all = all, none = disable all")

set(_hefra_package "${PROJECT_SOURCE_DIR}/python-core")
file(GLOB_RECURSE _hefra_component_inputs CONFIGURE_DEPENDS
  "${_hefra_package}/components/*.py"
  "${_hefra_package}/templates/*.j2")

# Scope CMake directory watches strictly to the active extension selection so
# unselected benchmarks/examples never trigger reconfigures or break builds.
set(_hefra_extension_manifests)
string(STRIP "${HEFRA_EXTENSIONS}" _hefra_ext_mode)
if(_hefra_ext_mode STREQUAL "none")
  # Watch no extension directories.
elseif(_hefra_ext_mode STREQUAL "" OR _hefra_ext_mode STREQUAL "hoisted")
  if(EXISTS "${PROJECT_SOURCE_DIR}/extensions")
    file(GLOB_RECURSE _hefra_hoisted_manifests CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/extensions/*/hefra_ext.py")
    list(APPEND _hefra_extension_manifests ${_hefra_hoisted_manifests})
    file(GLOB_RECURSE _hefra_hoisted_sources CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/extensions/*.cpp"
      "${PROJECT_SOURCE_DIR}/extensions/*.h"
      "${PROJECT_SOURCE_DIR}/extensions/*.hpp"
      "${PROJECT_SOURCE_DIR}/extensions/*.py")
  endif()
elseif(_hefra_ext_mode STREQUAL "all")
  foreach(_hefra_ext_root IN ITEMS extensions benchmarks examples)
    if(EXISTS "${PROJECT_SOURCE_DIR}/${_hefra_ext_root}")
      file(GLOB_RECURSE _hefra_layer_manifests CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/${_hefra_ext_root}/*/hefra_ext.py")
      list(APPEND _hefra_extension_manifests ${_hefra_layer_manifests})
      file(GLOB_RECURSE _hefra_layer_sources CONFIGURE_DEPENDS
        "${PROJECT_SOURCE_DIR}/${_hefra_ext_root}/*.cpp"
        "${PROJECT_SOURCE_DIR}/${_hefra_ext_root}/*.h"
        "${PROJECT_SOURCE_DIR}/${_hefra_ext_root}/*.hpp")
    endif()
  endforeach()
  if(EXISTS "${PROJECT_SOURCE_DIR}/extensions")
    file(GLOB_RECURSE _hefra_hoisted_py_sources CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/extensions/*.py")
  endif()
else()
  string(REPLACE "," ";" _hefra_ext_tokens "${_hefra_ext_mode}")
  foreach(_hefra_tok IN LISTS _hefra_ext_tokens)
    string(STRIP "${_hefra_tok}" _hefra_tok)
    string(REGEX REPLACE "^ext/" "extensions/" _hefra_tok "${_hefra_tok}")
    string(REGEX REPLACE "^bench/" "benchmarks/" _hefra_tok "${_hefra_tok}")
    string(REGEX REPLACE "^example/" "examples/" _hefra_tok "${_hefra_tok}")
    if(_hefra_tok MATCHES "^(extensions|benchmarks|examples)/[^/]+$")
      set(_hefra_ext_dir "${PROJECT_SOURCE_DIR}/${_hefra_tok}")
      if(EXISTS "${_hefra_ext_dir}")
        if(EXISTS "${_hefra_ext_dir}/hefra_ext.py")
          list(APPEND _hefra_extension_manifests "${_hefra_ext_dir}/hefra_ext.py")
        endif()
        file(GLOB_RECURSE _hefra_one_sources CONFIGURE_DEPENDS
          "${_hefra_ext_dir}/hefra_ext.py"
          "${_hefra_ext_dir}/*.cpp"
          "${_hefra_ext_dir}/*.h"
          "${_hefra_ext_dir}/*.hpp")
        if(_hefra_tok MATCHES "^extensions/")
          file(GLOB_RECURSE _hefra_one_py CONFIGURE_DEPENDS "${_hefra_ext_dir}/*.py")
        endif()
      endif()
    else()
      # Bare name shorthand: watch only matching subdirectories across layers.
      foreach(_hefra_ext_root IN ITEMS extensions benchmarks examples)
        set(_hefra_ext_dir "${PROJECT_SOURCE_DIR}/${_hefra_ext_root}/${_hefra_tok}")
        if(EXISTS "${_hefra_ext_dir}")
          if(EXISTS "${_hefra_ext_dir}/hefra_ext.py")
            list(APPEND _hefra_extension_manifests "${_hefra_ext_dir}/hefra_ext.py")
          endif()
          file(GLOB_RECURSE _hefra_one_sources CONFIGURE_DEPENDS
            "${_hefra_ext_dir}/hefra_ext.py"
            "${_hefra_ext_dir}/*.cpp"
            "${_hefra_ext_dir}/*.h"
            "${_hefra_ext_dir}/*.hpp")
        endif()
      endforeach()
    endif()
  endforeach()
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_hefra_component_inputs}
  ${_hefra_extension_manifests}
  "${_hefra_package}/component_spec.py"
  "${_hefra_package}/extension_spec.py"
  "${_hefra_package}/extensions.py"
  "${_hefra_package}/check_extension.py"
  "${_hefra_package}/generate.py")

set(HEFRA_COMPONENT_OUTPUT_DIR "${PROJECT_BINARY_DIR}/generated")
set(_hefra_selection
  "--project-root=${PROJECT_SOURCE_DIR}")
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
  COMMAND "${Python3_EXECUTABLE}" -B -m hefra.generate
          --output-dir "${HEFRA_COMPONENT_OUTPUT_DIR}" ${_hefra_selection}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMAND_ERROR_IS_FATAL ANY)
include("${HEFRA_COMPONENT_OUTPUT_DIR}/components.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${HEFRA_COMPONENT_OUTPUT_DIR}/DialectRegistration.inc"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/PassRegistration.inc"
  "${HEFRA_COMPONENT_OUTPUT_DIR}/extensions.cmake")
