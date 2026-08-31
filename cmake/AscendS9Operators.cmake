set(ASCEND_S9_SUPPORTED_OPERATORS greater concat index_add transpose square_sum_v1)

function(ascend_s9_resolve_operator operator_name output_variable)
  string(TOLOWER "${operator_name}" normalized_operator)
  list(FIND ASCEND_S9_SUPPORTED_OPERATORS "${normalized_operator}" operator_index)

  if(operator_index EQUAL -1)
    string(JOIN ", " supported_display ${ASCEND_S9_SUPPORTED_OPERATORS})
    message(
      FATAL_ERROR
      "Unsupported ASCEND_S9_OPERATOR='${operator_name}'. "
      "Supported operators: ${supported_display}"
    )
  endif()

  set(
    "${output_variable}"
    "${CMAKE_SOURCE_DIR}/operators/${normalized_operator}"
    PARENT_SCOPE
  )
endfunction()
