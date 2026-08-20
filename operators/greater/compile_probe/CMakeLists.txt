cmake_minimum_required(VERSION 3.19)

project(greater_compile_probe LANGUAGES CXX)

set(
  ASCENDC_NPU_SOC
  "Ascend910B2C"
  CACHE STRING
  "Concrete SoC passed to the CANN 8.5 fused Ascend C compiler"
)
option(
  ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE
  "Compile the INT32 Max/EQ implementation"
  OFF
)
option(
  ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR
  "Compile the INT32 strip-major multi-row implementation"
  OFF
)
if(ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR AND
   NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE)
  message(FATAL_ERROR "INT32 multi-row Vector requires Max/EQ compare")
endif()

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

set(greater_probe_variants fp16 fp32 bf16 int32 int8)
foreach(probe_variant IN LISTS greater_probe_variants)
  set(probe_target "greater_compile_probe_${probe_variant}")
  ascendc_fatbin_library(${probe_target} "${probe_target}.asc")
  # --npu-soc is a compiler-driver option.  ascendc_compile_options wraps
  # arguments in -Xaicore-start/-end, where BiSheng rejects --npu-soc.
  target_compile_options(
    ${probe_target}
    PRIVATE
      --npu-soc=${ASCENDC_NPU_SOC}
      --cce-auto-sync
      -O3
      -std=c++17
  )
  target_compile_definitions(
    ${probe_target}
    PRIVATE
      ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=$<BOOL:${ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE}>
      ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR=$<BOOL:${ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR}>
  )
endforeach()
