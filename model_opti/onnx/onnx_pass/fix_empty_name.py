from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer
from .base_pass import BasePass


@add_optimizer("fix-empty-name")
class _(BasePass):
    def __init__(self):
        self._num = 0

    def apply(self, model: OnnxModel):
        for node in model.nodes:
            if not node.name:
                node.proto.name = self.new_node_name(model, 'fix_empty_name')
        return OnnxModel(model.proto)
