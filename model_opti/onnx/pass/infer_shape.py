import onnx.shape_inference as shape_inference

from ..onnx_model import OnnxModel
from ..pass_registry import add_optimizer


@add_optimizer("infer-shape")
class ShapeInference:
    def apply(self, model: OnnxModel):
        model_pb = shape_inference.infer_shapes(model.proto)
        return OnnxModel(model_pb)
