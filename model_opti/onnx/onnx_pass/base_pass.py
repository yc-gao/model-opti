from ..onnx_model import OnnxModel


class BasePass:
    def __init__(self):
        self._num = 0

    def new_val_name(self, model: OnnxModel, hint=''):
        while model.get_vinfo(f'{hint}_{self._num}'):
            self._num += 1
        name = f'{hint}_{self._num}'
        self._num += 1
        return name

    def new_node_name(self, model: OnnxModel, hint=''):
        while model.get_node(f'{hint}_{self._num}'):
            self._num += 1
        name = f'{hint}_{self._num}'
        self._num += 1
        return name
