cmake_minimum_required(VERSION 3.19)

project(ascend_s9_naive_ops LANGUAGES C CXX)

set(ASCEND_S9_GREATER_PHYSICAL_PROBE "0" CACHE STRING
  "Diagnostic only: 0=off, 1=key10 nominal batches>=5, 2=key10 batchRows<=6, 3=FP32 key0 size")
set(ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS "16777216" CACHE STRING
  "FP32 key0 size threshold for physical probe 3")
if(NOT ASCEND_S9_GREATER_PHYSICAL_PROBE MATCHES "^[0-3]$")
  message(FATAL_ERROR "Greater physical probe must be 0, 1, 2 or 3")
endif()
if(NOT ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS MATCHES "^[1-9][0-9]*$" OR
   ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS GREATER 2147483647)
  message(FATAL_ERROR "Greater physical probe size threshold must be in 1..2147483647")
endif()

set(ASCEND_S9_OPERATOR "greater" CACHE STRING "Operator to configure")
set_property(
  CACHE ASCEND_S9_OPERATOR
  PROPERTY STRINGS greater square_sum_v1
)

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
option(
  ASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE
  "Repeat the SquareSumV1 key-2 executor for OJ route attribution"
  OFF
)
set(
  ASCEND_S9_GREATER_INNER_RUN_CORE_CAP
  "0"
  CACHE STRING
  "Maximum AIV cores for Greater INNER_RUN (0 uses all available cores)"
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
  ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH
  "Enable INT32 key-9 single-buffer batching for one-side-reused rows"
  OFF
)
option(
  ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE
  "Use signed Max plus equality masks for exact INT32 Greater"
  OFF
)
option(
  ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT
  "Broadcast a reused INT32 row in UB and issue one flat Max/EQ chain"
  OFF
)
set(
  ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS
  "0"
  CACHE STRING
  "INT32 one-side-reused INNER_RUN tile override (0 selects the calibrated production policy)"
)
set(
  ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK
  "0"
  CACHE STRING
  "Repeat selected exact INT32 Greater physical keys for OJ route attribution (0 disables the probe)"
)
option(
  ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE
  "Repeat only the exact INT32 key10 full-period executor leaf"
  OFF
)
set(
  ASCEND_S9_GREATER_KEY10_ARCH
  "CURRENT"
  CACHE STRING
  "Greater key10 architecture variant (CURRENT, FIXED_CONTROL, or STATIC_EVENTS)"
)
set_property(
  CACHE ASCEND_S9_GREATER_KEY10_ARCH
  PROPERTY STRINGS CURRENT FIXED_CONTROL STATIC_EVENTS
)
option(
  ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS
  "Bypass L2 for the streaming changing input of physical INT32 key10/key11"
  OFF
)
option(
  ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING
  "Use one packed MTE2 for eligible changing-input batches of physical INT32 key10/key11"
  OFF
)
option(
  ASCEND_S9_GREATER_KEY10_BATCH_PHASE
  "Rotate full INT32 key10 batches within each core-owned period"
  OFF
)
option(
  ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER
  "Issue OTHER before SELF on odd logical cores in FP32 dense streaming"
  OFF
)
set(
  ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP
  "1"
  CACHE STRING
  "Bounded output-local cross-outer group for exact INT32 key27/key28 (1, 2, or 4)"
)
set_property(
  CACHE ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP
  PROPERTY STRINGS 1 2 4
)
set(
  ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS
  "4096"
  CACHE STRING
  "FP32 contiguous single-buffer tile elements (4096 or 8192)"
)
set(
  ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK
  "0"
  CACHE STRING
  "Bypass L2 for FP32 dense streaming inputs (0=none, 1=self, 2=other, 3=both)"
)
set_property(
  CACHE ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK
  PROPERTY STRINGS 0 1 2 3
)
option(
  ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY
  "Prefer compact-gather over padded materialized-period when both INT8 plans are legal"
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
if(ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER)
  set(ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER_VALUE 1)
else()
  set(ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER_VALUE 0)
endif()

if(ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH)
  set(ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH_VALUE 1)
else()
  set(ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH_VALUE 0)
endif()

if(ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE)
  set(ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE_VALUE 1)
else()
  set(ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE_VALUE 0)
endif()

if(ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT)
  set(ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT_VALUE 1)
else()
  set(ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT_VALUE 0)
endif()

if(ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE)
  set(ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE_VALUE 1)
else()
  set(ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE_VALUE 0)
endif()

if(ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT")
  set(ASCEND_S9_GREATER_KEY10_ARCH_VALUE 0)
elseif(ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "FIXED_CONTROL")
  set(ASCEND_S9_GREATER_KEY10_ARCH_VALUE 1)
elseif(ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "STATIC_EVENTS")
  set(ASCEND_S9_GREATER_KEY10_ARCH_VALUE 2)
else()
  message(
    FATAL_ERROR
    "ASCEND_S9_GREATER_KEY10_ARCH must be CURRENT, FIXED_CONTROL, or STATIC_EVENTS"
  )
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

# Operator sources consume short, semantic configuration names. The legacy
# cache names remain only at this repository boundary so archived experiment
# commands keep reproducing the same build.
set(CONFIG_CORE_CAP ${ASCEND_S9_GREATER_INNER_RUN_CORE_CAP})
set(CONFIG_BATCH_ROWS ${ASCEND_S9_GREATER_MTE3_BATCH_ROWS})
set(CONFIG_DOUBLE_BUFFER_VALUE ${ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER_VALUE})
set(CONFIG_INT32_ROW_BATCH_VALUE ${ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH_VALUE})
set(CONFIG_INT32_MAX_EQ_VALUE ${ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE_VALUE})
set(CONFIG_INT32_UB_BROADCAST_VALUE ${ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT_VALUE})
set(CONFIG_INT32_TILE_CAP ${ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS})
set(CONFIG_INT32_ROUTE_PROBE_MASK ${ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK})
set(CONFIG_INT32_KEY10_FULL_PERIOD_PROBE_VALUE
    ${ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE_VALUE})
set(CONFIG_KEY10_ARCH_VARIANT ${ASCEND_S9_GREATER_KEY10_ARCH_VALUE})
if(ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS)
  set(CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS_VALUE 1)
else()
  set(CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS_VALUE 0)
endif()
if(ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING)
  set(CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING_VALUE 1)
else()
  set(CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING_VALUE 0)
endif()
set(CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP
    ${ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP})
set(CONFIG_FP32_DENSE_TILE ${ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS})
set(CONFIG_FP32_DENSE_L2_BYPASS_MASK
    ${ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK})
foreach(request_order_option KEY10_BATCH_PHASE FP32_DENSE_INPUT_ORDER)
  if(ASCEND_S9_GREATER_${request_order_option})
    set(CONFIG_${request_order_option}_VALUE 1)
  else()
    set(CONFIG_${request_order_option}_VALUE 0)
  endif()
endforeach()
if(ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY)
  set(CONFIG_INT8_COMPACT_PRIORITY_VALUE 1)
else()
  set(CONFIG_INT8_COMPACT_PRIORITY_VALUE 0)
endif()
set(CONFIG_MATERIALIZED_PERIOD_VALUE ${ASCEND_S9_GREATER_MATERIALIZED_PERIOD_VALUE})
set(CONFIG_CROSS_SCALAR_PERIOD_VALUE ${ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD_VALUE})
set(CONFIG_SAVE_KERNEL_TEMPS ${ASCEND_S9_SAVE_KERNEL_TEMPS})
if(ASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE)
  set(CONFIG_SQUARE_SUM_KEY2_PROBE_VALUE 1)
else()
  set(CONFIG_SQUARE_SUM_KEY2_PROBE_VALUE 0)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AscendS9Operators.cmake")
ascend_s9_resolve_operator("${ASCEND_S9_OPERATOR}" ASCEND_S9_OPERATOR_DIR)

if(ASCEND_S9_OPERATOR STREQUAL "greater")
  if(NOT ASCEND_S9_GREATER_PHYSICAL_PROBE STREQUAL "0" AND
     (NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK STREQUAL "0" OR
      ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE OR
      ASCEND_S9_GREATER_KEY10_BATCH_PHASE OR
      ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER OR
      NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT"))
    message(FATAL_ERROR "Physical probes must be built separately from route/leaf/order/architecture experiments")
  endif()
  if(ASCEND_S9_GREATER_KEY10_BATCH_PHASE AND
     ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER)
    message(FATAL_ERROR "Build the two request-order experiments separately")
  endif()
  if(ASCEND_S9_GREATER_KEY10_BATCH_PHASE AND
     (NOT ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS OR
      ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING OR
      NOT ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP STREQUAL "1"))
    message(FATAL_ERROR "Key10 batch phase requires the original L2-bypass pipeline")
  endif()
  if(ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER AND
     (NOT ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK STREQUAL "3" OR
      NOT ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS STREQUAL "4096"))
    message(FATAL_ERROR "FP32 input order requires dual input bypass and tile4096")
  endif()
  if(ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT AND
     (NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
      NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE))
    message(
      FATAL_ERROR
      "INT32 UB-broadcast flat mode requires reused-row batching and Max/EQ"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS AND
     (NOT ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER OR
      NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
      NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE OR
      NOT ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT))
    message(
      FATAL_ERROR
      "INT32 pipeline changing-input L2 bypass requires the audited exact INT32 pipeline configuration"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS AND
     (NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK STREQUAL "0" OR
      ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE OR
      NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT"))
    message(
      FATAL_ERROR
      "INT32 pipeline changing-input L2 bypass cannot be combined with key10 probes or architecture variants"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING AND
     (NOT ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS OR
      NOT ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER OR
      NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
      NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE OR
      NOT ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT))
    message(
      FATAL_ERROR
      "INT32 pipeline contiguous changing MTE2 requires the L2-bypass exact INT32 pipeline baseline"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP MATCHES "^(1|2|4)$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP must be 1, 2, or 4"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP STREQUAL "1" AND
     (NOT ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS OR
      ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING OR
      NOT ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER OR
      NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
      NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE OR
      NOT ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT))
    message(
      FATAL_ERROR
      "grouped INT32 cross-outer requires the L2-bypass exact INT32 pipeline baseline and packed-MTE2 OFF"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP STREQUAL "1" AND
     (NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK STREQUAL "0" OR
      ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE OR
      NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT"))
    message(
      FATAL_ERROR
      "grouped INT32 cross-outer cannot be combined with probes or key10 architecture variants"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING AND
     (NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK STREQUAL "0" OR
      ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE OR
      NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT"))
    message(
      FATAL_ERROR
      "INT32 pipeline contiguous changing MTE2 cannot be combined with key10 probes or architecture variants"
    )
  endif()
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
  if(NOT ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS MATCHES "^[0-9]+$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS must be a non-negative integer"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK MATCHES
      "^(0|1024|144704000|170917888|180355072)$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK must be 0 or one of the audited A/B/C/key10 masks"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE AND
     NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK STREQUAL "0")
    message(
      FATAL_ERROR
      "key10 full-period probe requires the physical route-probe mask to be 0"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT" AND
     NOT ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK STREQUAL "0")
    message(
      FATAL_ERROR
      "key10 architecture variants require route-probe mask 0"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT" AND
     ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE)
    message(
      FATAL_ERROR
      "key10 architecture variants do not combine with the full-period probe"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_KEY10_ARCH STREQUAL "CURRENT" AND
     (NOT ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER OR
      NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
      NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE OR
      NOT ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT))
    message(
      FATAL_ERROR
      "key10 architecture variants require the audited exact INT32 pipeline configuration"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE AND
     (NOT ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER OR
      NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
      NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE OR
      NOT ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT))
    message(
      FATAL_ERROR
      "key10 full-period probe requires the audited exact INT32 pipeline configuration"
    )
  endif()
  if(ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS GREATER 0)
    if(NOT ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH OR
       NOT ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE OR
       NOT ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT)
      message(
        FATAL_ERROR
        "INT32 tile cap requires reused-row batching, Max/EQ and UB-broadcast flat mode"
      )
    endif()
    math(
      EXPR ASCEND_S9_GREATER_INT32_MAX_TILE_REMAINDER
      "${ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS} % 64"
    )
    if(ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS GREATER 12160 OR
       NOT ASCEND_S9_GREATER_INT32_MAX_TILE_REMAINDER EQUAL 0)
      message(
        FATAL_ERROR
        "ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS must be 0 or a 64-element-aligned value in [64, 12160]"
      )
    endif()
  endif()
  if(NOT ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS MATCHES "^(4096|8192)$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS must be 4096 or 8192"
    )
  endif()
  if(NOT ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK MATCHES "^(0|1|2|3)$")
    message(
      FATAL_ERROR
      "ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK must be 0, 1, 2, or 3"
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
