import onnxoptimizer

from ..onnx_model import OnnxModel
from ..pass_registry import add_optimizer


@add_optimizer("eliminate-cast")
class EliminateCast:
    def apply(self, model: OnnxModel):
        return OnnxModel(
            onnxoptimizer.optimize(
                model.proto,
                passes=['eliminate_nop_cast'])
        )
