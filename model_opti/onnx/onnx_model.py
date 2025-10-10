import itertools

import onnx
from onnx import ModelProto

from .onnx_tensor import OnnxTensor
from .onnx_node import OnnxNode


class OnnxModel:
    def _reindex(self, model_pb: ModelProto):
        self._model_pb = model_pb

        self._name2vinfo = {
            x.name: x
            for x in itertools.chain(
                self._model_pb.graph.value_info,
                self._model_pb.input,
                self._model_pb.output,
            )
        }
        self._name2input = {
            x.name: x
            for x in self._model_pb.input
        }
        self._name2output = {
            x.name: x
            for x in self._model_pb.output
        }

        self._name2tensor = {
            initializer.name: OnnxTensor(initializer)
            for initializer in self._model_pb.graph.initializer
        }
        self._name2node = {
            node.name: OnnxNode(node)
            for node in self._model_pb.graph.node
        }
        self._oname2node = {
            output: node for node in self._name2node.values() for output in node.output_names()
        }

    @classmethod
    def from_file(cls, fpath):
        return cls(onnx.load(fpath))

    def __init__(self, model_pb: ModelProto) -> None:
        self._reindex(model_pb)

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
    def nodes(self):
        return self._name2node.values()

    def get_vinfo(self, name):
        return self._name2vinfo.get(name)

    def get_input(self, name):
        return self._name2input.get(name)

    def get_output(self, name):
        return self._name2output.get(name)

    def get_tensor(self, name):
        return self._name2tensor.get(name)

    def get_node(self, name):
        return self._name2node.get(name)

    def get_node_by_output(self, name):
        return self._oname2node.get(name)

    def topological_sort(self):
        sorted_nodes = []

        def dfs(name, node_visited=None):
            if node_visited is None:
                node_visited = set()
            if node := self.get_node_by_output(name):
                if node.name not in node_visited:
                    node_visited.add(node.name)
                    for input_name in node.input_names:
                        dfs(input_name, node_visited)
                    sorted_nodes.append(node)

        for output_name in self.output_names:
            dfs(output_name)

        model_pb = self.proto
        model_pb.graph.node[:] = [x.proto for x in sorted_nodes]
        self._reindex(model_pb)

    def prune(self):
        inputs_visited = []
        tensor_visited = []
        vinfo_visited = []
        node_visited = []

        def dfs(name, meno=None):
            if meno is None:
                meno = set()

            if name in meno:
                return
            meno.add(name)

            if vinfo := self.get_input(name):
                inputs_visited.append(vinfo)
            elif tensor := self.get_tensor(name):
                tensor_visited.append(tensor.proto)
                vinfo_visited.append(self.get_vinfo(name))
            else:
                node: OnnxNode = self.get_node_by_output(name)
                if node.name not in meno:
                    meno.add(node.name)

                    vinfo_visited.append(self.get_vinfo(name))
                    for input_name in node.input_names:
                        dfs(input_name, node_visited)
                    node_visited.append(node.proto)

        for output_name in self.output_names:
            dfs(output_name)

        model_pb = self.proto
        model_pb.graph.input[:] = inputs_visited
        model_pb.graph.initializer[:] = tensor_visited
        model_pb.graph.value_info[:] = vinfo_visited
        model_pb.graph.node[:] = node_visited
        self._reindex(model_pb)

    def extract(self, input_names, output_names):
        model_pb = ModelProto()
        model_pb.CopyFrom(self.proto)
        model_pb.graph.input[:] = [
            self.get_vinfo(name) for name in input_names
        ]
        model_pb.graph.output[:] = [
            self.get_vinfo(name) for name in output_names
        ]

        model = OnnxModel(model_pb)
        model.prune()
        return model
