target_sources(hefraCompiler PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/Entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Arena.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Index.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Logical.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Resolve.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/CudaPlan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Scheduled.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/HdsEmit.cpp")
