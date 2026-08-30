cmake_minimum_required(VERSION 3.19)

project(greater_register_predicate_probe LANGUAGES CXX)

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

ascendc_fatbin_library(
  greater_register_predicate_probe
  "greater_register_predicate_probe.asc"
)
target_compile_options(
  greater_register_predicate_probe
  PRIVATE
    --npu-soc=${ASCENDC_NPU_SOC}
    --cce-auto-sync
    -O3
    -std=c++17
)

