set(stage1_sources
  "${CMAKE_CURRENT_LIST_DIR}/Entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Analyze.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Numeric.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/Template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ArtifactScan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/SwitchReplay.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/RegionEvidence.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/BootstrapReplay.cpp")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT MSVC)
  set_property(SOURCE ${stage1_sources} APPEND PROPERTY
    COMPILE_OPTIONS -fno-rtti -fexceptions -fno-fast-math -ffp-contract=off)
elseif(MSVC)
  set_property(SOURCE ${stage1_sources} APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
endif()
target_sources(hefraCompiler PRIVATE ${stage1_sources})
unset(stage1_sources)
