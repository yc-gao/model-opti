import onnx
from onnx import ModelProto
from onnx.utils import Extractor
import onnx.shape_inference as shape_inference

from .onnx_tensor import OnnxTensor
from .onnx_node import OnnxNode


class OnnxModel:
    @classmethod
    def from_file(cls, fpath, infer_shapes: bool = False):
        return cls(onnx.load(fpath), infer_shapes)

    def __init__(self, model_pb: ModelProto, infer_shapes: bool = False) -> None:
        if infer_shapes:
            model_pb = shape_inference.infer_shapes(model_pb)
        self._model_pb = model_pb

        self._tensors = [
            OnnxTensor(initializer) for initializer in self._model_pb.graph.initializer
        ]
        self._name2tensor = {
            tensor.name: tensor
            for tensor in self._tensors
        }

        self._nodes = [
            OnnxNode(node) for node in self._model_pb.graph.node
        ]
        self._name2node = {
            node.name: node
            for node in self._nodes
        }

        self._name2vinfo = {
            vinfo.name: vinfo
            for vinfo in self._model_pb.graph.value_info
        } | {
            vinfo.name: vinfo
            for vinfo in self._model_pb.graph.input
        } | {
            vinfo.name: vinfo
            for vinfo in self._model_pb.graph.output
        }

    def to_file(self, fpath):
        onnx.save(self._model_pb, fpath)

    @property
    def proto(self):
        return self._model_pb

    @property
    def ir_version(self):
        return self._model_pb.ir_version

    @property
    def opsets(self):
        return tuple(x for x in self._model_pb.opset_import)

    @property
    def domain(self):
        return self._model_pb.domain

    @property
    def input_names(self):
        return tuple(x.name for x in self._model_pb.graph.input)

    @property
    def output_names(self):
        return tuple(x.name for x in self._model_pb.graph.output)

    @property
    def tensors(self):
        return tuple(self._tensors)

    @property
    def nodes(self):
        return tuple(self._nodes)

    def get_vinfo(self, name):
        return self._name2vinfo.get(name)

    def get_tensor(self, name):
        return self._name2tensor.get(name)

    def get_node(self, name):
        return self._name2node.get(name)

    def extract(self, input_names: list[str], output_names: list[str]):
        e = Extractor(self._model_pb)
        extracted = e.extract_model(input_names, output_names)
        return OnnxModel(extracted)
