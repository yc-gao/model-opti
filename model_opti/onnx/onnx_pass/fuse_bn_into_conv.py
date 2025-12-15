import onnxoptimizer

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("fuse-bn-into-conv")
class EliminateDeadend:
    def apply(self, model: OnnxModel):
        return OnnxModel(
            onnxoptimizer.optimize(
                model.proto,
                passes=['fuse_bn_into_conv'])
        )


