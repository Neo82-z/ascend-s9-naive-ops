npu_op_kernel_options(
  square_sum_v1_kernels
  ALL
  OPTIONS
    "-DCONFIG_KEY2_ROUTE_PROBE=${CONFIG_SQUARE_SUM_KEY2_PROBE_VALUE}"
)

npu_op_kernel_sources(
  square_sum_v1_kernels
  OP_TYPE SquareSumV1
  KERNEL_FILE square_sum_v1.cpp
)

npu_op_kernel_library(
  square_sum_v1_kernels
  SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}"
  TILING_LIBRARY square_sum_v1_optiling
)

npu_op_package_add("${package_name}" LIBRARY square_sum_v1_kernels)
