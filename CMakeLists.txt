cmake_minimum_required(VERSION 3.19)

project(ascend_s9_naive_ops LANGUAGES C CXX)

set(ASCEND_S9_OPERATOR "greater" CACHE STRING "Operator to configure")
set_property(CACHE ASCEND_S9_OPERATOR PROPERTY STRINGS greater)

option(
  ASCEND_S9_METADATA_ONLY
  "Validate repository metadata without loading the CANN toolchain"
  OFF
)
option(
  ASCEND_S9_SAVE_KERNEL_TEMPS
  "Keep intermediate kernel compiler files for inspection"
  OFF
)
set(
  ASCEND_S9_GREATER_INNER_RUN_CORE_CAP
  "0"
  CACHE STRING
  "Maximum AIV cores for Greater INNER_RUN (0 uses all available cores)"
)
set(
  ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF
  "none"
  CACHE STRING
  "INT32 key 9 executor probe: none, per-row, reused-self, reused-other, or reused-self-other-zero-step"
)
set_property(
  CACHE ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF
  PROPERTY STRINGS
    none per-row reused-self reused-other reused-self-other-zero-step
)
set(
  ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_COMPUTE_REPEATS
  "1"
  CACHE STRING
  "INT32 key 9 exact-vector compute repetitions (1 or 4)"
)
set_property(
  CACHE ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_COMPUTE_REPEATS
  PROPERTY STRINGS 1 4
)
set(
  ASCEND_S9_GREATER_MTE3_BATCH_ROWS
  "8"
  CACHE STRING
  "Maximum rows in one Greater INNER_RUN batch/period tile (1, 4, or 8)"
)
option(
  ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER
  "Enable the path-local Greater INNER_RUN double-buffer schedule"
  OFF
)
option(
  ASCEND_S9_GREATER_MATERIALIZED_PERIOD
  "Enable the experimental Greater whole-period materialization policy"
  OFF
)
option(
  ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD
  "Enable the experimental Greater cross-broadcast scalar-period policy"
  OFF
)

if(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF STREQUAL "none")
  set(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF_VALUE 0)
elseif(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF STREQUAL "per-row")
  set(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF_VALUE 1)
elseif(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF STREQUAL "reused-self")
  set(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF_VALUE 2)
elseif(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF STREQUAL "reused-other")
  set(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF_VALUE 3)
elseif(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF STREQUAL "reused-self-other-zero-step")
  set(ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF_VALUE 4)
else()
  message(
    FATAL_ERROR
    "ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF has an invalid probe"
  )
endif()

if(NOT ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_COMPUTE_REPEATS MATCHES "^(1|4)$")
  message(
    FATAL_ERROR
    "ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_COMPUTE_REPEATS must be 1 or 4"
  )
endif()
if(
  NOT ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF STREQUAL "none"
  AND NOT ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_COMPUTE_REPEATS STREQUAL "1"
)
  message(
    FATAL_ERROR
    "INT32 key 9 leaf and compute amplification probes are mutually exclusive"
  )
endif()

if(ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER)
  set(ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER_VALUE 1)
else()
  set(ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER_VALUE 0)
endif()

if(ASCEND_S9_GREATER_MATERIALIZED_PERIOD)
  set(ASCEND_S9_GREATER_MATERIALIZED_PERIOD_VALUE 1)
else()
  set(ASCEND_S9_GREATER_MATERIALIZED_PERIOD_VALUE 0)
endif()

if(ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD)
  set(ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD_VALUE 1)
else()
  set(ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD_VALUE 0)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AscendS9Operators.cmake")
ascend_s9_resolve_operator("${ASCEND_S9_OPERATOR}" ASCEND_S9_OPERATOR_DIR)

if(ASCEND_S9_OPERATOR STREQUAL "greater")
  if(NOT ASCEND_S9_GREATER_INNER_RUN_CORE_CAP MATCHES "^[0-9]+$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_INNER_RUN_CORE_CAP must be a non-negative integer"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_MTE3_BATCH_ROWS MATCHES "^(1|4|8)$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_MTE3_BATCH_ROWS must be 1, 4, or 8"
    )
  endif()
endif()

foreach(required_path
    "${ASCEND_S9_OPERATOR_DIR}/CMakeLists.txt"
    "${ASCEND_S9_OPERATOR_DIR}/op_host/CMakeLists.txt"
    "${ASCEND_S9_OPERATOR_DIR}/op_kernel/CMakeLists.txt")
  if(NOT EXISTS "${required_path}")
    message(FATAL_ERROR "Operator layout is incomplete: ${required_path}")
  endif()
endforeach()

if(ASCEND_S9_METADATA_ONLY)
  message(STATUS "Metadata check: ${ASCEND_S9_OPERATOR}")
  message(STATUS "Operator directory: ${ASCEND_S9_OPERATOR_DIR}")
  add_custom_target(
    metadata ALL
    COMMAND
      "${CMAKE_COMMAND}" -E echo
      "Ascend S9 metadata is valid for ${ASCEND_S9_OPERATOR}"
    VERBATIM
  )
  return()
endif()

if(APPLE OR NOT UNIX)
  message(FATAL_ERROR "Device builds require a Linux CANN development host")
endif()

set(vendor_name "customize" CACHE STRING "Custom operator vendor name")
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Ascend compute unit")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
  message(
    FATAL_ERROR
    "Set ASCEND_CANN_PACKAGE_PATH to the CANN 8.5.0 installation root"
  )
endif()

find_package(
  ASC
  REQUIRED
  HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
)

set(package_name "${vendor_name}")
npu_op_package(
  "${package_name}"
  TYPE RUN
  CONFIG
    ENABLE_SOURCE_PACKAGE True
    ENABLE_BINARY_PACKAGE True
    INSTALL_PATH "${CMAKE_BINARY_DIR}"
)

add_subdirectory("${ASCEND_S9_OPERATOR_DIR}" "operators/${ASCEND_S9_OPERATOR}")
