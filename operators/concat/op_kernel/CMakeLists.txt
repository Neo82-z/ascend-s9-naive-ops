npu_op_kernel_sources(
  concat_kernels
  OP_TYPE Concat
  KERNEL_FILE concat.cpp
)
npu_op_kernel_library(
  concat_kernels
  SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}"
  TILING_LIBRARY concat_optiling
)
npu_op_package_add("${package_name}" LIBRARY concat_kernels)
