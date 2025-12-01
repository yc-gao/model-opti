import onnxoptimizer

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("eliminate-shape")
class EliminateShape:
    def apply(self, model: OnnxModel):
        return OnnxModel(
            onnxoptimizer.optimize(
                model.proto,
                passes=['eliminate_shape_op'])
        )
