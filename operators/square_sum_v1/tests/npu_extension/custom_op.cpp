#include <torch/extension.h>
#include "../common/pytorch_npu_helper.hpp"

using namespace at;

at::Tensor custom_op(
    const at::Tensor &input,
    const at::IntArrayRef &axes,
    bool keepDims,
    const at::IntArrayRef &outputShape)
{
    at::Tensor output = at::empty(outputShape, input.options());
    EXEC_NPU_CMD(aclnnSquareSumV1, input, axes, keepDims, output);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("custom_op", &custom_op, "SquareSumV1 correctness harness");
}
