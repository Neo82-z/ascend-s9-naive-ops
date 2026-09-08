cmake_minimum_required(VERSION 3.19)

project(greater_vector_issue_probe LANGUAGES CXX)

set(
  ASCENDC_NPU_SOC
  "Ascend910B2C"
  CACHE STRING
  "Concrete 910B stepping used by the standalone vector-issue probe"
)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(FATAL_ERROR "Source the CANN 8.5.0 set_env.sh before configuring")
endif()

find_package(
  ASC
  REQUIRED
  HINTS "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
)
enable_language(ASC)

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(
    CMAKE_INSTALL_PREFIX
    "${CMAKE_BINARY_DIR}/out"
    CACHE PATH
    "Probe output directory"
    FORCE
  )
endif()

set(
  vector_issue_variants
  row_loop
  repeat_stride
  flat_count
  int32_row_loop
  int32_flat_materialized
  int32_ub_broadcast_flat
  int32_row_padded_batch
  int32_compact_batch
  int32_gather_compact_batch
  int32_gather_reciprocal_compact_batch
  int32_gather_lut_compact_batch
  compact_run300_mte2_roofline
  dense_transport_full
  dense_fp32_count
  dense_fp32_repeat
  key10_rect_mte2
  key10_contig_mte2
  key10_rect_mte3
  key10_contig_mte3
  key10_rect_duplex
  key10_contig_duplex
  key10_rect_duplex_independent
  key10_contig_duplex_independent
  key10_rect_duplex_input_bypass
  key10_rect_duplex_output_bypass
  key10_rect_duplex_both_bypass
  window_quotient40
  window_bidirectional40
  window_round_robin40
  window_domain_same
  window_stagger1
  window_colour2
)
foreach(probe_variant IN LISTS vector_issue_variants)
  set(probe_target "greater_vector_issue_${probe_variant}")
  ascendc_fatbin_library(${probe_target} "${probe_target}.asc")
  target_compile_options(
    ${probe_target}
    PRIVATE
      --npu-soc=${ASCENDC_NPU_SOC}
      --cce-auto-sync
      --cce-auto-sync-log=${CMAKE_CURRENT_BINARY_DIR}/${probe_target}.sync.log
      -g
      -O3
      -std=c++17
  )
endforeach()

add_executable(
  greater_vector_issue_runner
  "${CMAKE_CURRENT_SOURCE_DIR}/runner.cpp"
)
find_path(
  ASCENDCL_INCLUDE_DIR
  NAMES acl/acl.h
  HINTS
    "$ENV{ASCEND_HOME_PATH}/include"
    "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include"
  NO_DEFAULT_PATH
)
if(NOT ASCENDCL_INCLUDE_DIR)
  message(FATAL_ERROR "Cannot find acl/acl.h under ASCEND_HOME_PATH")
endif()
find_library(
  ASCENDCL_LIBRARY
  NAMES ascendcl
  HINTS
    "$ENV{ASCEND_HOME_PATH}/lib64"
    "$ENV{ASCEND_HOME_PATH}/aarch64-linux/lib64"
    "$ENV{ASCEND_HOME_PATH}/runtime/lib64"
  NO_DEFAULT_PATH
)
if(NOT ASCENDCL_LIBRARY)
  message(FATAL_ERROR "Cannot find libascendcl.so under ASCEND_HOME_PATH")
endif()
target_include_directories(
  greater_vector_issue_runner
  PRIVATE
    "${ASCENDCL_INCLUDE_DIR}"
)
target_compile_options(
  greater_vector_issue_runner
  PRIVATE
    -O2
    -std=c++17
    -D_GLIBCXX_USE_CXX11_ABI=0
    -Wall
    -Werror
)
target_link_libraries(
  greater_vector_issue_runner
  PRIVATE
    "${ASCENDCL_LIBRARY}"
)
set_target_properties(
  greater_vector_issue_runner
  PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_INSTALL_PREFIX}/bin"
)
