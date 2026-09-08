#include <torch/extension.h>
#include "../common/pytorch_npu_helper.hpp"

using namespace at;

at::Tensor custom_op(
    const at::Tensor &self,
    const at::Tensor &index,
    const at::Tensor &source,
    int64_t dim)
{
    at::Tensor output = at::empty_like(self);
    EXEC_NPU_CMD(aclnnIndexAdd, self, index, source, dim, output);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("custom_op", &custom_op, "IndexAdd correctness harness");
}
