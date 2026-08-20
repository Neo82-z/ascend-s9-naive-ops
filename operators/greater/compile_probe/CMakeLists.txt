cmake_minimum_required(VERSION 3.19)

project(greater_compile_probe LANGUAGES CXX)

set(
  ASCENDC_NPU_SOC
  "Ascend910B2C"
  CACHE STRING
  "Concrete SoC passed to the CANN 8.5 fused Ascend C compiler"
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
endforeach()
