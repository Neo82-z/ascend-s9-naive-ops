set(greater_host_source "${CMAKE_CURRENT_SOURCE_DIR}/op_host/greater.cpp")
set(greater_tiling_header "${CMAKE_CURRENT_SOURCE_DIR}/op_host/greater_tiling.h")
set(greater_kernel_source "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/greater.cpp")

foreach(required_source
    "${greater_host_source}"
    "${greater_tiling_header}"
    "${greater_kernel_source}")
  if(NOT EXISTS "${required_source}")
    message(
      FATAL_ERROR
      "Greater v0 is not implemented yet: missing ${required_source}"
    )
  endif()
endforeach()

add_subdirectory(op_host)
add_subdirectory(op_kernel)
