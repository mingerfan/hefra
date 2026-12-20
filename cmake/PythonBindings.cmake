# Reuse upstream MLIR's source groups, without its RegisterEverything target.
function(hefra_add_python_bindings)
  if(NOT TARGET MLIRPythonSources.Core OR NOT MLIR_INSTALL_AGGREGATE_OBJECTS)
    message(FATAL_ERROR "The MLIR build lacks Python source groups or aggregate objects. Run uv run --locked ./scripts/init.")
  endif()
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
  include(AddLLVM)
  include(AddMLIR)
  set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
  set(Python_INCLUDE_DIR "${Python3_INCLUDE_DIRS}")
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind 2.9 CONFIG REQUIRED)
  include(AddMLIRPython)

  # Build only core Python APIs and the selected dialect source groups.
  set(groups MLIRPythonSources.Core)
  set(upstream_targets)
  get_property(own_dialects GLOBAL PROPERTY HEFRA_ODS_DIALECTS)
  foreach(dialect IN LISTS own_dialects)
    get_target_property(root HefraODS_${dialect} HEFRA_PY_ROOT)
    declare_mlir_python_sources(HefraDialectPython_${dialect}
      ROOT_DIR "${root}" SOURCES "dialects/${dialect}.py")
    list(APPEND groups HefraDialectPython_${dialect})
  endforeach()
  if(own_dialects OR NOT HEFRA_PROFILE STREQUAL "default")
    list(APPEND upstream_targets mlir-tblgen)
  endif()
  foreach(dialect IN LISTS HEFRA_SELECTED_DIALECTS)
    set(group "MLIRPythonSources.Dialects.${dialect}")
    if(TARGET "${group}")
      list(APPEND groups "${group}")
    endif()
  endforeach()
  # These upstream wrappers import sibling Python modules at import time. The
  # source-group metadata doesn't describe those Python-only dependencies.
  if("linalg" IN_LIST HEFRA_SELECTED_DIALECTS)
    list(APPEND groups MLIRPythonSources.Dialects.math)
  endif()
  if("linalg" IN_LIST HEFRA_SELECTED_DIALECTS OR "scf" IN_LIST HEFRA_SELECTED_DIALECTS OR
     "gpu" IN_LIST HEFRA_SELECTED_DIALECTS OR "memref" IN_LIST HEFRA_SELECTED_DIALECTS)
    list(APPEND groups MLIRPythonSources.Dialects.arith)
  endif()
  list(REMOVE_DUPLICATES groups)
  declare_mlir_python_extension(HefraPythonRegistration
    MODULE_NAME _hefraRegistration
    ROOT_DIR "${PROJECT_SOURCE_DIR}/src/Bindings"
    SOURCES PythonRegistration.cpp RegistrationCAPI.h CompilerCAPI.h)
  target_include_directories(HefraPythonRegistration INTERFACE
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>")
  list(APPEND groups HefraPythonRegistration)
  include("${HEFRA_COMPONENT_OUTPUT_DIR}/extensions.cmake")

  _flatten_mlir_python_targets(flat_groups ${groups})
  cmake_path(SET llvm_build NORMALIZE "${LLVM_DIR}/../../..")
  foreach(group IN LISTS flat_groups)
    # Imported generated sources have no dependency edges across the two Ninja
    # trees. Build every generated file explicitly (including enum bindings).
    get_target_property(sources "${group}" INTERFACE_SOURCES)
    foreach(source IN LISTS sources)
      cmake_path(IS_PREFIX llvm_build "${source}" NORMALIZE generated_upstream)
      if(generated_upstream)
        list(APPEND upstream_targets "${source}")
      endif()
    endforeach()
    get_target_property(libs "${group}" mlir_python_EMBED_CAPI_LINK_LIBS)
    if(libs)
      list(APPEND upstream_targets ${libs})
    endif()
  endforeach()
  list(APPEND upstream_targets MLIRTransformUtils ${HEFRA_MLIR_TARGETS} ${hefra_extension_link_libs})
  list(REMOVE_DUPLICATES upstream_targets)
  file(GENERATE OUTPUT "${HEFRA_COMPONENT_OUTPUT_DIR}/python-targets.cmake"
    CONTENT "set(HEFRA_PYTHON_MLIR_TARGETS \"${upstream_targets}\")\n")

  # Keep the managed import path separate from any legacy _native artifacts.
  set(package_dir "${PROJECT_BINARY_DIR}/mlir-python/hefra/_mlir")
  # Manual CMake reconfiguration may reuse a build directory with a different
  # selection. Do not leave Python wrappers for previously selected dialects.
  set(package_groups "${PROJECT_BINARY_DIR}/generated/python-source-groups.txt")
  if(EXISTS "${package_groups}")
    file(READ "${package_groups}" previous_groups)
    if(NOT "${previous_groups}" STREQUAL "${flat_groups}\n")
      file(REMOVE_RECURSE "${package_dir}")
    endif()
  endif()
  file(CONFIGURE OUTPUT "${package_groups}" CONTENT "${flat_groups}\n")
  set(package_install "python/hefra/_mlir")
  set_target_properties(hefra_runtime PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${package_dir}/_mlir_libs" INSTALL_RPATH "$ORIGIN")
  install(TARGETS hefra_runtime LIBRARY DESTINATION "${package_install}/_mlir_libs"
    COMPONENT HefraPythonModules)
  install(FILES "${PROJECT_SOURCE_DIR}/include/hefra/DispatchABI.h"
                "${PROJECT_SOURCE_DIR}/include/hefra/ExtFunc.h"
    DESTINATION "python/hefra/include/hefra" COMPONENT HefraPythonModules)

  install(FILES "${PROJECT_SOURCE_DIR}/include/hefra/Hardware/HwQueryCAPI.h"
    DESTINATION "python/hefra/include/hefra/Hardware" COMPONENT HefraPythonModules)

  set(MLIR_BINDINGS_PYTHON_NB_DOMAIN hefra)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(LLVM_COMPILER_IS_GCC_COMPATIBLE ON)
  endif()
  # Imported upstream bindings expect this compile definition when embedded.
  add_compile_definitions(MLIR_PYTHON_PACKAGE_PREFIX=hefra._mlir.)
  include_directories(SYSTEM ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
  add_mlir_python_common_capi_library(HefraPythonCAPI
    INSTALL_COMPONENT HefraPythonModules
    INSTALL_DESTINATION "${package_install}/_mlir_libs"
    OUTPUT_DIRECTORY "${package_dir}/_mlir_libs"
    DECLARED_SOURCES ${groups})
  # The upstream core Python module includes Rewrite.cpp. The upstream
  # MLIRCAPITransforms target bundles its C API together with all standard
  # pass registration entry points. Use just the unmodified rewrite C API
  # source so a no-pass profile need not link MLIRTransforms.
  list(GET MLIR_INCLUDE_DIRS 0 mlir_include)
  cmake_path(GET mlir_include PARENT_PATH mlir_source)
  target_sources(HefraPythonCAPI PRIVATE
    "${PROJECT_SOURCE_DIR}/src/Bindings/RegistrationCAPI.cpp"
    "${PROJECT_SOURCE_DIR}/src/Bindings/CompilerCAPI.cpp"
    "${PROJECT_SOURCE_DIR}/src/Hardware/HwQueryCAPI.cpp"
    "${mlir_source}/lib/CAPI/Transforms/Rewrite.cpp"
    ${hefra_extension_objects})
  # The aggregate normally inherits LLVM's -fno-exceptions. Catch errors at
  # our ABI boundary without enabling RTTI or changing other MLIR sources.
  if(MSVC)
    set(capi_flags /EHsc)
  else()
    set(capi_flags -fexceptions -fvisibility=hidden -fvisibility-inlines-hidden)
  endif()
  set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/Hardware/HwQueryCAPI.cpp"
                      "${PROJECT_SOURCE_DIR}/src/Bindings/CompilerCAPI.cpp"
    APPEND PROPERTY COMPILE_OPTIONS ${capi_flags})
  set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/Hardware/HwQueryCAPI.cpp"
    APPEND PROPERTY COMPILE_DEFINITIONS HEFRA_HW_CAPI_EXPORTS)
  target_include_directories(HefraPythonCAPI PRIVATE "${HEFRA_COMPONENT_OUTPUT_DIR}")
  if(hefra_extension_check_targets)
    add_dependencies(HefraPythonCAPI ${hefra_extension_check_targets})
  endif()
  target_link_libraries(HefraPythonCAPI PRIVATE
    hefraCompiler MLIRTransformUtils ${hefra_extension_link_libs})
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Even an empty extension selection has one runtime owner; don't let
    # --as-needed discard it just because there are no registration thunks.
    target_link_libraries(HefraPythonCAPI PRIVATE
      "-Wl,--push-state,--no-as-needed" hefra_runtime "-Wl,--pop-state")
  else()
    target_link_libraries(HefraPythonCAPI PRIVATE hefra_runtime)
  endif()
  # Upstream sets INSTALL_RPATH to $ORIGIN. Also keep the build-tree
  # dependency on the colocated runtime relocatable.
  set_property(TARGET HefraPythonCAPI PROPERTY BUILD_RPATH_USE_ORIGIN ON)
  add_mlir_python_modules(HefraPythonModules
    ROOT_PREFIX "${package_dir}"
    INSTALL_PREFIX "${package_install}"
    MLIR_BINDINGS_PYTHON_NB_DOMAIN hefra
    COMMON_CAPI_LINK_LIBS HefraPythonCAPI
    DECLARED_SOURCES ${groups})
  if(hefra_extension_device_targets)
    add_dependencies(HefraPythonModules ${hefra_extension_device_targets})
  endif()
  if(hefra_extension_python_outputs)
    add_custom_target(HefraExtensionPythonSources DEPENDS ${hefra_extension_python_outputs})
    add_dependencies(HefraPythonModules HefraExtensionPythonSources)
  endif()
endfunction()
