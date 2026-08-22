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
    ASCEND_S9_GREATER_INNER_RUN_CORE_CAP=${ASCEND_S9_GREATER_INNER_RUN_CORE_CAP}
    ASCEND_S9_GREATER_MTE3_BATCH_ROWS=${ASCEND_S9_GREATER_MTE3_BATCH_ROWS}
    ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER=${ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER_VALUE}
    ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH=${ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH_VALUE}
    ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT=${ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT_VALUE}
    ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS=${ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS}
    ASCEND_S9_GREATER_MATERIALIZED_PERIOD=${ASCEND_S9_GREATER_MATERIALIZED_PERIOD_VALUE}
    ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD=${ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD_VALUE}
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
