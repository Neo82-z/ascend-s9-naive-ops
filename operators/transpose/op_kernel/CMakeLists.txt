npu_op_kernel_options(
  transpose_kernels
  ALL
  OPTIONS
    "-DCONFIG_ROUTE_PROBE_MASK=${CONFIG_TRANSPOSE_ROUTE_PROBE_MASK}"
)

npu_op_kernel_sources(transpose_kernels OP_TYPE Transpose KERNEL_FILE transpose.cpp)
npu_op_kernel_library(transpose_kernels SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}" TILING_LIBRARY transpose_optiling)
npu_op_package_add("${package_name}" LIBRARY transpose_kernels)
