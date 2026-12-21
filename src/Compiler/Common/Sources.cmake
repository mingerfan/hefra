target_sources(hefraCompiler PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/CpuFeatures.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Sha256Simd.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Limits.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Driver.cpp")
