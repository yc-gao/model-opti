from onnx import TensorProto
import onnx.numpy_helper as numpy_helper


class OnnxTensor:
    @classmethod
    def from_numpy(cls, data, name: str = None):
        return cls(numpy_helper.from_array(data, name))

    def __init__(self, tensor_pb: TensorProto) -> None:
        self._tensor_pb = tensor_pb

    @property
    def proto(self):
        return self._tensor_pb

    @property
    def name(self):
        return self._tensor_pb.name

    @property
    def data_type(self):
        return self._tensor_pb.data_type

    @property
    def shape(self):
        return tuple(x for x in self._tensor_pb.dims)

    def to_numpy(self):
        return numpy_helper.to_array(self._tensor_pb)
