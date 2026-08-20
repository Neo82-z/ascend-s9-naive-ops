# This experiment changes only the INT32 vector formula.  Host tiling keeps
# the conservative legacy UB estimate so an ON/OFF profile has identical
# block, period and batch-row decisions.
set(
  greater_kernel_compile_options
  "-DASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=${ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE_VALUE}"
  "-DASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR=${ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR_VALUE}"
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
