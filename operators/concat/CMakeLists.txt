set(concat_host_source "${CMAKE_CURRENT_SOURCE_DIR}/op_host/concat.cpp")
set(concat_tiling_header "${CMAKE_CURRENT_SOURCE_DIR}/op_host/concat_tiling.h")
set(concat_kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/concat.cpp")

foreach(required_source
    "${concat_host_source}"
    "${concat_tiling_header}"
    "${concat_kernel_source}")
  if(NOT EXISTS "${required_source}")
    message(FATAL_ERROR "Concat implementation is incomplete: ${required_source}")
  endif()
endforeach()

add_subdirectory(op_host)
add_subdirectory(op_kernel)
