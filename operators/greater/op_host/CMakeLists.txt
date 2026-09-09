set(greater_host_sources "${CMAKE_CURRENT_SOURCE_DIR}/greater.cpp")

npu_op_code_gen(
  SRC ${greater_host_sources}
  PACKAGE "${package_name}"
  OUT_DIR "${ASCEND_AUTOGEN_PATH}"
)

file(GLOB greater_autogen_aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB greater_autogen_proto_sources "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
file(GLOB greater_autogen_fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")

set_source_files_properties(
  ${greater_autogen_aclnn_sources}
  ${greater_autogen_proto_sources}
  ${greater_autogen_fallback_sources}
  PROPERTIES GENERATED TRUE
)

npu_op_library(greater_opapi ACLNN ${greater_autogen_aclnn_sources})
npu_op_library(
  greater_opproto
  GRAPH
  ${greater_host_sources}
  ${greater_autogen_proto_sources}
)
npu_op_library(
  greater_optiling
  TILING
  ${greater_host_sources}
  ${greater_autogen_fallback_sources}
)

target_compile_definitions(
  greater_optiling
  PRIVATE
    CONFIG_FP32_DENSE_HALF_CORES=$<BOOL:${ASCEND_S9_GREATER_FP32_DENSE_HALF_CORES}>
    CONFIG_KEY10_CURRENT_ZERO=${CONFIG_KEY10_CURRENT_ZERO_VALUE}
    CONFIG_CORE_CAP=${CONFIG_CORE_CAP}
    CONFIG_BATCH_ROWS=${CONFIG_BATCH_ROWS}
    CONFIG_DOUBLE_BUFFER=${CONFIG_DOUBLE_BUFFER_VALUE}
    CONFIG_INT32_ROW_BATCH=${CONFIG_INT32_ROW_BATCH_VALUE}
    CONFIG_INT32_MAX_EQ=${CONFIG_INT32_MAX_EQ_VALUE}
    CONFIG_INT32_UB_BROADCAST=${CONFIG_INT32_UB_BROADCAST_VALUE}
    CONFIG_INT32_TILE_CAP=${CONFIG_INT32_TILE_CAP}
    CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP=${CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP}
    CONFIG_FP32_DENSE_TILE=${CONFIG_FP32_DENSE_TILE}
    CONFIG_INT8_COMPACT_PRIORITY=${CONFIG_INT8_COMPACT_PRIORITY_VALUE}
    CONFIG_MATERIALIZED_PERIOD=${CONFIG_MATERIALIZED_PERIOD_VALUE}
    CONFIG_CROSS_SCALAR_PERIOD=${CONFIG_CROSS_SCALAR_PERIOD_VALUE}
)

target_compile_options(greater_opapi PRIVATE -fvisibility=hidden)
target_compile_options(greater_opproto PRIVATE -fvisibility=hidden)
target_compile_options(greater_optiling PRIVATE -fvisibility=hidden)
target_include_directories(
  greater_optiling
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)

npu_op_package_add(
  "${package_name}"
  LIBRARY
    greater_opapi
    greater_opproto
    greater_optiling
)
