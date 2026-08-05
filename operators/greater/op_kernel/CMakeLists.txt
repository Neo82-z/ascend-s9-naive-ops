if(ASCEND_S9_SAVE_KERNEL_TEMPS)
  npu_op_kernel_options(
    greater_kernels
    ALL
    OPTIONS --save-temp-files
  )
endif()

npu_op_kernel_sources(
  greater_kernels
  OP_TYPE Greater
  COMPUTE_UNIT "${ASCEND_COMPUTE_UNIT}"
  KERNEL_FILE greater.cpp
)

npu_op_kernel_library(
  greater_kernels
  SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}"
  TILING_LIBRARY greater_optiling
)

npu_op_package_add("${package_name}" LIBRARY greater_kernels)
