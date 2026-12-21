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
set(ENV{HEFRA_PROFILE} "${HEFRA_PROFILE}") # also used by hefra._build.generate
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/python-core/_build/profiles.py"
  "${PROJECT_SOURCE_DIR}/python-core/_build/dependencies.py")
if(NOT HEFRA_PROFILE STREQUAL "default")
  # Direct preset invocations and build.py must consume the same ready tree.
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "from pathlib import Path; from hefra._build.dependencies import require_ready; print(require_ready(Path.cwd()).llvm_build)"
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
find_package(Threads REQUIRED)
include(cmake/Components.cmake)
if(NOT HEFRA_PROFILE STREQUAL "default")
  list(APPEND HEFRA_MLIR_TARGETS "LLVM${LLVM_NATIVE_ARCH}CodeGen")
endif()
# Native ODS and passes use these libraries independently of which optional
# upstream dialects/passes are exposed in the profile.
list(APPEND HEFRA_MLIR_TARGETS MLIRBytecodeOpInterface MLIRControlFlowInterfaces
  MLIRFunctionInterfaces MLIRInferTypeOpInterface MLIRSideEffectInterfaces
  MLIRArithDialect MLIRFuncDialect MLIRFuncTransforms MLIRTransformUtils)
foreach(target IN LISTS HEFRA_MLIR_TARGETS)
  if(NOT TARGET "${target}")
    message(FATAL_ERROR "The selected MLIR package does not provide ${target}")
  endif()
endforeach()

add_library(hefraCompiler STATIC
  src/Hardware/HwQuerySnapshot.cpp
  src/Dialect/Registration.cpp
  src/Dialect/FHE/FHEAttrs.cpp
  src/Dialect/FHE/FHEDialect.cpp
  src/Dialect/RNS/RNSDialect.cpp
  src/Dialect/Flow/FlowDialect.cpp
  src/Dialect/Stream/StreamDialect.cpp
  src/Dialect/HAL/HALDialect.cpp
  src/Dialect/VM/VMDialect.cpp
  src/Transforms/Passes.cpp
  src/Transforms/FheToRns/Arithmetic.cpp
  src/Transforms/FheToRns/Boundary.cpp
  src/Transforms/FheToRns/ConvertFheToRns.cpp
  src/Transforms/FheToRns/KeySwitch.cpp
  src/Transforms/FheToRns/LevelAndScale.cpp
  src/Transforms/FheToRns/Lowering.cpp
  src/Transforms/VerifyFheCryptoContract.cpp
  src/Transforms/VerifyRnsArtifact.cpp
  src/Transforms/FlowFusePointwise.cpp)
# Expose the hardware queries through the C adapter, not a C++/STL DSO ABI.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT MSVC)
  set_property(SOURCE src/Hardware/HwQuerySnapshot.cpp APPEND PROPERTY
    COMPILE_OPTIONS -fvisibility=hidden -fvisibility-inlines-hidden)
endif()
set_target_properties(hefraCompiler PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(hefraCompiler PUBLIC cxx_std_17)
target_include_directories(hefraCompiler PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${HEFRA_COMPONENT_OUTPUT_DIR}")
target_include_directories(hefraCompiler SYSTEM PUBLIC ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
separate_arguments(_llvm_definitions NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_options(hefraCompiler PUBLIC ${_llvm_definitions})
target_link_libraries(hefraCompiler PUBLIC ${HEFRA_MLIR_TARGETS} LLVMSupport Threads::Threads)
if(NOT LLVM_ENABLE_RTTI)
  if(MSVC)
    target_compile_options(hefraCompiler PUBLIC /GR-)
  else()
    target_compile_options(hefraCompiler PUBLIC -fno-rtti)
  endif()
endif()

# Link the same VM/registry as the standalone runtime. The Python bundle
# never requires a CUDA driver, even when compiling offline CUDA sidecars.
block()
  set(HEFRA_ENABLE_CUDA OFF)
  set(BUILD_TESTING OFF)
  add_subdirectory(runtime EXCLUDE_FROM_ALL)
endblock()
target_include_directories(hefra_runtime PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${HEFRA_COMPONENT_OUTPUT_DIR}")
target_compile_definitions(hefra_runtime PRIVATE HEFRA_ENFORCE_SELECTED_HOST_PREFIXES=1)

# Each compiler track owns its explicit list, not a separate library/DSO.
include(src/Compiler/Common/Sources.cmake)
include(src/Compiler/Stage1/Sources.cmake)
include(src/Compiler/Offline/Sources.cmake)
include(src/Compiler/Physical/Sources.cmake)
include(src/Compiler/Subprogram/Sources.cmake)
include(src/Transforms/Stage2/Sources.cmake)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT MSVC)
  get_target_property(compiler_sources hefraCompiler SOURCES)
  list(FILTER compiler_sources INCLUDE REGEX "(^|/)src/Compiler/")
  set_property(SOURCE ${compiler_sources} APPEND PROPERTY
    COMPILE_OPTIONS -fvisibility=hidden -fvisibility-inlines-hidden)
endif()

include(cmake/PythonBindings.cmake)
# BuildMLIR consumes this tool target alongside the selected upstream libraries.
list(APPEND HEFRA_MLIR_TARGETS mlir-tblgen)
hefra_add_python_bindings()

if(HEFRA_PROFILE STREQUAL "aot-cuda")
  target_sources(hefraCompiler PRIVATE
    src/Codegen/NVPTX/LowerFlowPointwiseToNVVM.cpp
    src/Codegen/NVPTX/PointwiseInput.cpp
    src/Codegen/NVPTX/KernelBuilder.cpp
    src/Codegen/NvptxEmit.cpp)
  target_link_libraries(hefraCompiler PRIVATE LLVMNVPTXCodeGen LLVMNVPTXDesc LLVMNVPTXInfo
    MLIRNVVMDialect MLIRLLVMDialect MLIRNVVMToLLVMIRTranslation MLIRLLVMToLLVMIRTranslation
    MLIRBuiltinToLLVMIRTranslation MLIRTargetLLVMIRExport)
  target_compile_definitions(hefraCompiler PRIVATE HEFRA_ENABLE_NVPTX_CODEGEN=1)
  target_compile_definitions(HefraPythonCAPI PRIVATE HEFRA_ENABLE_NVPTX_CODEGEN=1)
endif()

include(cmake/AddHefraDialect.cmake)
hefra_add_dialect(fhe    include/hefra/Dialect/FHE/FHEDialect.td)
hefra_add_dialect(rns    include/hefra/Dialect/RNS/RNSDialect.td)
hefra_add_dialect(flow   include/hefra/Dialect/Flow/FlowDialect.td)
hefra_add_dialect(stream include/hefra/Dialect/Stream/StreamDialect.td)
hefra_add_dialect(hal    include/hefra/Dialect/HAL/HALDialect.td)
hefra_add_dialect(vm     include/hefra/Dialect/VM/VMDialect.td)

# Declare this source group *after* PythonBindings has set native include paths.
# MLIR 23 uses a local Python target's INCLUDE_DIRECTORIES as a single source
# root; a subsequent directory-wide include_directories() corrupts that root.
get_property(dialects GLOBAL PROPERTY HEFRA_ODS_DIALECTS)
foreach(dialect IN LISTS dialects)
  list(APPEND ods_python_files "dialects/${dialect}.py")
endforeach()
declare_mlir_python_sources(HefraODSPythonSources
  ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}/ods" SOURCES ${ods_python_files})
add_mlir_python_sources_target(HefraODSPython
  SOURCES_TARGETS HefraODSPythonSources
  OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/mlir-python/hefra/_mlir"
  INSTALL_DIR "python/hefra/_mlir" INSTALL_COMPONENT HefraPythonModules)
add_dependencies(HefraPythonModules HefraODSPython)

# No debug info or LTO bitcode; keep object files ready for section GC.
set_property(TARGET hefraCompiler PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(hefraCompiler PRIVATE -g0 -ffunction-sections -fdata-sections)
endif()
