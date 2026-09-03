set(
  greater_kernel_compile_options
  "-DCONFIG_INT32_MAX_EQ=${CONFIG_INT32_MAX_EQ_VALUE}"
  "-DCONFIG_INT32_UB_BROADCAST=${CONFIG_INT32_UB_BROADCAST_VALUE}"
  "-DCONFIG_INT32_ROUTE_PROBE_MASK=${CONFIG_INT32_ROUTE_PROBE_MASK}"
  "-DCONFIG_INT32_KEY10_FULL_PERIOD_PROBE=${CONFIG_INT32_KEY10_FULL_PERIOD_PROBE_VALUE}"
  "-DCONFIG_KEY10_ARCH_VARIANT=${CONFIG_KEY10_ARCH_VARIANT}"
  "-DCONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS=${CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS_VALUE}"
  "-DCONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING=${CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING_VALUE}"
)
if(CONFIG_SAVE_KERNEL_TEMPS)
  list(APPEND greater_kernel_compile_options --save-temp-files)
endif()
npu_op_kernel_options(
  greater_kernels
  ALL
  OPTIONS ${greater_kernel_compile_options}
)

npu_op_kernel_sources(
  greater_kernels
  OP_TYPE Greater
  KERNEL_FILE greater.cpp
)

npu_op_kernel_library(
  greater_kernels
  SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}"
  TILING_LIBRARY greater_optiling
)

npu_op_package_add("${package_name}" LIBRARY greater_kernels)
