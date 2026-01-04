from functools import reduce

import onnx
import onnx.helper as helper
import onnx.numpy_helper as numpy_helper
import onnxoptimizer

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


# TODO: review
@add_optimizer("convert-1x1conv-to-matmul")
class _:
    def __init__(self):
        self._num = 0

    def get_shape(self, vinfo):
        return [
            dim.dim_value if dim.HasField('dim_value') else -1
            for dim in vinfo.type.tensor_type.shape.dim
        ]

    def get_name(self, model, hint):
        if model.get_vinfo(f'{hint}_1x1conv_{self._num}'):
            self._num += 1
        name = f'{hint}_1x1conv_{self._num}'
        self._num += 1
        return name

    def insert_reshape(self, model: OnnxModel, model_pb, tensor, new_shape, output_name=None):
        shape_name = self.get_name(model, tensor)
        shape = helper.make_tensor(shape_name, onnx.TensorProto.INT64, [
                                   len(new_shape)], new_shape)
        model_pb.graph.initializer.append(shape)

        output_name = output_name or self.get_name(model, tensor)
        reshape_node = helper.make_node(
            'Reshape', [tensor, shape_name], [output_name])
        model_pb.graph.node.append(reshape_node)
        return output_name

    def apply(self, model: OnnxModel):
        model_pb = model.proto
        for node in model.nodes:
            if node.op_type != "Conv":
                continue

            x_vinfo = model.get_vinfo(node.input_names[0])
            if x_vinfo is None:
                continue
            x_shape = self.get_shape(x_vinfo)
            if x_shape[0] != 1:
                continue

            y_vinfo = model.get_vinfo(node.output_names[0])
            if y_vinfo is None:
                continue
            y_shape = self.get_shape(y_vinfo)
            if y_shape[0] != 1:
                continue

            weight_tensor = model.get_tensor(node.input_names[1])
            if any([x != 1 for x in weight_tensor.shape[2:]]):
                continue

            model_pb.graph.initializer.append(
                numpy_helper.from_array(
                    weight_tensor.to_numpy().reshape(weight_tensor.shape[:2]),
                    weight_tensor.name)
            )
            model_pb.graph.initializer.remove(weight_tensor.proto)

            # insert input reshape
            new_x_tensor = self.insert_reshape(
                model,
                model_pb,
                x_vinfo.name,
                [x_shape[1], reduce(lambda a, b: a * b, x_shape[2:])]
            )

            # insert matmul node
            matmul_node = helper.make_node('MatMul', [weight_tensor.name, new_x_tensor], [
                                           self.get_name(model, node.name)])
            model_pb.graph.node.append(matmul_node)
            model_pb.graph.node.remove(node.proto)

            # insert output reshape
            self.insert_reshape(
                model, model_pb, matmul_node.output[0], y_shape, y_vinfo.name)

        return OnnxModel(model_pb)
