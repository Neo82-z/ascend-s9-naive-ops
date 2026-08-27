set(square_sum_v1_host_sources "${CMAKE_CURRENT_SOURCE_DIR}/square_sum_v1.cpp")

npu_op_code_gen(
  SRC ${square_sum_v1_host_sources}
  PACKAGE "${package_name}"
  OUT_DIR "${ASCEND_AUTOGEN_PATH}"
)

file(GLOB square_sum_v1_autogen_aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB square_sum_v1_autogen_proto_sources "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
file(GLOB square_sum_v1_autogen_fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")

set_source_files_properties(
  ${square_sum_v1_autogen_aclnn_sources}
  ${square_sum_v1_autogen_proto_sources}
  ${square_sum_v1_autogen_fallback_sources}
  PROPERTIES GENERATED TRUE
)

npu_op_library(square_sum_v1_opapi ACLNN ${square_sum_v1_autogen_aclnn_sources})
npu_op_library(
  square_sum_v1_opproto
  GRAPH
  ${square_sum_v1_host_sources}
  ${square_sum_v1_autogen_proto_sources}
)
npu_op_library(
  square_sum_v1_optiling
  TILING
  ${square_sum_v1_host_sources}
  ${square_sum_v1_autogen_fallback_sources}
)

target_compile_options(square_sum_v1_opapi PRIVATE -fvisibility=hidden)
target_compile_options(square_sum_v1_opproto PRIVATE -fvisibility=hidden)
target_compile_options(square_sum_v1_optiling PRIVATE -fvisibility=hidden)
target_include_directories(
  square_sum_v1_optiling
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)

npu_op_package_add(
  "${package_name}"
  LIBRARY
    square_sum_v1_opapi
    square_sum_v1_opproto
    square_sum_v1_optiling
)
