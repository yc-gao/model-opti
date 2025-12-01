from ..onnx_model import OnnxModel
from ..pass_registry import add_optimizer


@add_optimizer("eliminate-tensor-quantize")
class EliminateTensorQuantize:
    def apply(self, model: OnnxModel):
        # TODO: impl
        return model
