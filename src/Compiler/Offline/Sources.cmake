set(offline_sources "${CMAKE_CURRENT_LIST_DIR}/Entry.cpp")
target_sources(hefraCompiler PRIVATE ${offline_sources})
set_property(SOURCE ${offline_sources} APPEND PROPERTY
  INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/runtime/include")
unset(offline_sources)
