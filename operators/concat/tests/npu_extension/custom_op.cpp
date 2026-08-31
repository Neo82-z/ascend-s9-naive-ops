#include <torch/extension.h>
#include "../common/pytorch_npu_helper.hpp"

using tensor_list = std::vector<at::Tensor>;
using namespace at;

at::Tensor custom_op(
    const tensor_list &inputs,
    int64_t dim,
    const at::IntArrayRef &outputShape)
{
    at::Tensor output = at::empty(outputShape, inputs[0].options());
    at::TensorList inputList(inputs);
    EXEC_NPU_CMD(aclnnConcat, inputList, dim, output);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("custom_op", &custom_op, "Concat correctness harness");
}
