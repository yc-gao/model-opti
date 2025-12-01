import onnxoptimizer

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("eliminate-identity")
class EliminateIdentity:
    def apply(self, model: OnnxModel):
        return OnnxModel(
            onnxoptimizer.optimize(
                model.proto,
                passes=['eliminate_identity'])
        )
