import onnxoptimizer

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("eliminate-deadend")
class EliminateDeadend:
    def apply(self, model: OnnxModel):
        return OnnxModel(
            onnxoptimizer.optimize(
                model.proto,
                passes=['eliminate_deadend'])
        )

