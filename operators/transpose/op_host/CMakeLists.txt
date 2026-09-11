set(transpose_host_sources "${CMAKE_CURRENT_SOURCE_DIR}/transpose.cpp")
npu_op_code_gen(SRC ${transpose_host_sources} PACKAGE "${package_name}" OUT_DIR "${ASCEND_AUTOGEN_PATH}")
file(GLOB transpose_autogen_aclnn_sources "${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp")
file(GLOB transpose_autogen_proto_sources "${ASCEND_AUTOGEN_PATH}/op_proto.cc")
file(GLOB transpose_autogen_fallback_sources "${ASCEND_AUTOGEN_PATH}/fallback_*.cpp")
set_source_files_properties(${transpose_autogen_aclnn_sources} ${transpose_autogen_proto_sources} ${transpose_autogen_fallback_sources} PROPERTIES GENERATED TRUE)
npu_op_library(transpose_opapi ACLNN ${transpose_autogen_aclnn_sources})
npu_op_library(transpose_opproto GRAPH ${transpose_host_sources} ${transpose_autogen_proto_sources})
npu_op_library(transpose_optiling TILING ${transpose_host_sources} ${transpose_autogen_fallback_sources})
target_compile_definitions(transpose_optiling PRIVATE
  CONFIG_DMA_PIPELINE=$<BOOL:${ASCEND_S9_TRANSPOSE_DMA_PIPELINE}>
  CONFIG_RECTANGLE=$<BOOL:${ASCEND_S9_TRANSPOSE_RECTANGLE}>
  CONFIG_COMPACT_AXES=$<BOOL:${ASCEND_S9_TRANSPOSE_COMPACT_AXES}>
  CONFIG_GENERAL_RECTANGLES=$<BOOL:${ASCEND_S9_TRANSPOSE_GENERAL_RECTANGLES}>
  CONFIG_PACKED_MATRICES=$<BOOL:${ASCEND_S9_TRANSPOSE_PACKED_MATRICES}>)
target_compile_options(transpose_opapi PRIVATE -fvisibility=hidden)
target_compile_options(transpose_opproto PRIVATE -fvisibility=hidden)
target_compile_options(transpose_optiling PRIVATE -fvisibility=hidden)
target_include_directories(transpose_optiling PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
npu_op_package_add("${package_name}" LIBRARY transpose_opapi transpose_opproto transpose_optiling)

set(TRANSPOSE_KEY2_COALESCE_VALUE 0)
if(ASCEND_S9_TRANSPOSE_KEY2_COALESCE_OUTPUT_GROUPS)
  set(TRANSPOSE_KEY2_COALESCE_VALUE 1)
endif()
foreach(target transpose_optiling transpose_opproto)
  target_compile_definitions(${target} PRIVATE CONFIG_KEY2_COALESCE_OUTPUT_GROUPS=${TRANSPOSE_KEY2_COALESCE_VALUE})
endforeach()
