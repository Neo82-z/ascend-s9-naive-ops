# Compile-time INT32 experiments are kept explicit in the embedded kernel.
# Host tiling receives the corresponding switches separately and records the
# selected UB/batch policy in the build evidence.
set(
  greater_kernel_compile_options
  "-DASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=${ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE_VALUE}"
  "-DASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT=${ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT_VALUE}"
  "-DASCEND_S9_GREATER_DIAGNOSTIC_INT32_UB_BATCH2_REPEAT=${ASCEND_S9_GREATER_DIAGNOSTIC_INT32_UB_BATCH2_REPEAT_VALUE}"
)
if(ASCEND_S9_SAVE_KERNEL_TEMPS)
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
