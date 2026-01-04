from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("fix-empty-name")
class _:
    def __init__(self):
        self._num = 0

    def get_node_name(self, model: OnnxModel):
        while model.get_node(f'fix_empty_name_{self._num}'):
            self._num += 1
        name = f'fix_empty_name_{self._num}'
        self._num += 1
        return name

    def apply(self, model: OnnxModel):
        for node in model.nodes:
            if not node.name:
                node.proto.name = self.get_node_name(model)
        return OnnxModel(model.proto)
