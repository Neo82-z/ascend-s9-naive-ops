set(concat_host_sources "${CMAKE_CURRENT_SOURCE_DIR}/concat.cpp")

npu_op_code_gen(
  SRC ${concat_host_sources}
  PACKAGE "${package_name}"
  OUT_DIR "${ASCEND_AUTOGEN_PATH}"
)

file(GLOB concat_autogen_aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB concat_autogen_proto_sources "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
file(GLOB concat_autogen_fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")
set_source_files_properties(
  ${concat_autogen_aclnn_sources}
  ${concat_autogen_proto_sources}
  ${concat_autogen_fallback_sources}
  PROPERTIES GENERATED TRUE
)

npu_op_library(concat_opapi ACLNN ${concat_autogen_aclnn_sources})
npu_op_library(concat_opproto GRAPH ${concat_host_sources} ${concat_autogen_proto_sources})
npu_op_library(concat_optiling TILING ${concat_host_sources} ${concat_autogen_fallback_sources})
target_compile_options(concat_opapi PRIVATE -fvisibility=hidden)
target_compile_options(concat_opproto PRIVATE -fvisibility=hidden)
target_compile_options(concat_optiling PRIVATE -fvisibility=hidden)
target_include_directories(concat_optiling PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
npu_op_package_add("${package_name}" LIBRARY concat_opapi concat_opproto concat_optiling)
