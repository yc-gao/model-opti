import onnxoptimizer

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("fuse-matmul-add-into-gemm")
class EliminateDeadend:
    def apply(self, model: OnnxModel):
        return OnnxModel(
            onnxoptimizer.optimize(
                model.proto,
                passes=['fuse_matmul_add_bias_into_gemm'])
        )


