cmake_minimum_required(VERSION 3.25)
if(NOT URL MATCHES "^https://" OR NOT DEFINED ARCHIVE OR NOT DEFINED SHA256)
  message(FATAL_ERROR "Set an HTTPS URL, ARCHIVE, and SHA256 for the locked LLVM download")
endif()

file(DOWNLOAD "${URL}" "${ARCHIVE}"
  EXPECTED_HASH "SHA256=${SHA256}"
  TLS_VERIFY ON TIMEOUT 900 INACTIVITY_TIMEOUT 60
  SHOW_PROGRESS STATUS download_status)
list(GET download_status 0 download_code)
if(NOT download_code EQUAL 0)
  message(FATAL_ERROR "LLVM download failed: ${download_status}")
endif()
