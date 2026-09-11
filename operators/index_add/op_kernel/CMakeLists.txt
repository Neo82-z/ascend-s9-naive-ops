set(INDEX_ADD_BF16_VECTOR_VALUE 0)
if(ASCEND_S9_INDEX_ADD_BF16_VECTOR_ACCUMULATE)
  set(INDEX_ADD_BF16_VECTOR_VALUE 1)
endif()
npu_op_kernel_options(
  index_add_kernels
  ALL
  OPTIONS
    "-DCONFIG_BF16_VECTOR_ACCUMULATE=${INDEX_ADD_BF16_VECTOR_VALUE}"
    "-DCONFIG_ROUTE_PROBE_MASK=${CONFIG_INDEX_ADD_ROUTE_PROBE_MASK}"
)

npu_op_kernel_sources(index_add_kernels OP_TYPE IndexAdd KERNEL_FILE index_add.cpp)
npu_op_kernel_library(index_add_kernels SRC_BASE "${CMAKE_CURRENT_SOURCE_DIR}" TILING_LIBRARY index_add_optiling)
npu_op_package_add("${package_name}" LIBRARY index_add_kernels)
