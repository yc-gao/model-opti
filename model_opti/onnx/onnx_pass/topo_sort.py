import onnx.shape_inference as shape_inference

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("topo-sort")
class _:
    def apply(self, model: OnnxModel):
        model_pb = model.proto

        output2node = {
            output_name: node
            for node in model.nodes
            for output_name in node.output_names
        }
        sorted_nodes = []
        sorted_tensors = []

        def dfs(output_name):
            if tensor := model.get_tensor(output_name):
                if tensor not in sorted_tensors:
                    sorted_tensors.append(tensor)
            elif node := output2node.get(output_name):
                if node not in sorted_nodes:
                    for input_name in node.input_names:
                        dfs(input_name)
                    sorted_nodes.append(node)

        for output_name in model.output_names:
            dfs(output_name)

        del model_pb.graph.node[:]
        model_pb.graph.node.extend([node.proto for node in sorted_nodes])

        del model_pb.graph.initializer[:]
        model_pb.graph.initializer.extend([
            tensor.proto for tensor in sorted_tensors
        ])
        return OnnxModel(model_pb)
