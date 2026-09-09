#ifndef INDEX_ADD_BF16_PLAN_H
#define INDEX_ADD_BF16_PLAN_H
#include <cstdint>
namespace index_add_plan {
constexpr uint32_t BF16_VECTOR_CHUNK = 256U;
constexpr uint32_t BF16_VECTOR_WORK_BYTES = 2U * BF16_VECTOR_CHUNK * sizeof(float);
}
#endif
