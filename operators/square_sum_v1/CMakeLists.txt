set(square_sum_v1_host_source "${CMAKE_CURRENT_SOURCE_DIR}/op_host/square_sum_v1.cpp")
set(square_sum_v1_tiling_header "${CMAKE_CURRENT_SOURCE_DIR}/op_host/square_sum_v1_tiling.h")
set(square_sum_v1_kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/square_sum_v1.cpp")

foreach(required_source
    "${square_sum_v1_host_source}"
    "${square_sum_v1_tiling_header}"
    "${square_sum_v1_kernel_source}")
  if(NOT EXISTS "${required_source}")
    message(FATAL_ERROR "SquareSumV1 skeleton is incomplete: ${required_source}")
  endif()
endforeach()

add_subdirectory(op_host)
add_subdirectory(op_kernel)
