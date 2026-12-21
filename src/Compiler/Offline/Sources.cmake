set(offline_sources
  "${CMAKE_CURRENT_LIST_DIR}/Entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Batch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Encode.cpp")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT MSVC)
  set_property(SOURCE ${offline_sources} APPEND PROPERTY
    COMPILE_OPTIONS -fexceptions -ffp-contract=off)
endif()
target_sources(hefraCompiler PRIVATE ${offline_sources})
set_property(SOURCE ${offline_sources} APPEND PROPERTY
  INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/runtime/include")
unset(offline_sources)
