# Compile the example's registration code into the existing MLIR runtime.
# Its Python extension only calls that entry point; it does not link MLIR again.
declare_mlir_python_extension(HefraCseDemoPasses
  MODULE_NAME _hefraExamplePasses
  ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES PythonRegistration.cpp MarkModule.h)
list(APPEND groups HefraCseDemoPasses)
list(APPEND hefra_example_pass_sources "${CMAKE_CURRENT_LIST_DIR}/MarkModule.cpp")
