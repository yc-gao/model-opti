from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer
import numpy as np
from onnx import helper
import onnx.numpy_helper as numpy_helper


@add_optimizer("fuse-conv-constmul")
class FuseConvConstMul:
    def __init__(self):
        self._fused_count = 0
        self._num = 0
    def get_output2node(self, model):
        output2node = {
                output_name: node
                for node in model.nodes
                for output_name in node.output_names
            }
        return output2node
    def get_name(self, model, hint):
        if model.get_vinfo(f'{hint}_conv_math_{self._num}'):
            self._num += 1
        name = f'{hint}_conv_math_{self._num}'
        self._num += 1
        return name
    def apply(self, model: OnnxModel):
        output2node = self.get_output2node(model)
        for node in model.nodes:
            if node.op_type not in ('Mul', 'Div'):
                continue
            (conv_node_name, scale_tensor_name) = node.input_names
            conv_node = output2node.get(conv_node_name)
            if not conv_node:
                (scale_tensor_name, conv_node_name) = node.input_names
            conv_node = output2node.get(conv_node_name)
            if not conv_node or conv_node.op_type != 'Conv':
                continue
            scale_tensor = model.get_tensor(scale_tensor_name)
            if not scale_tensor:
                continue
            scale_val = scale_tensor.to_numpy()
            if scale_val.size != 1:
                continue
            if node.op_type == 'Div':
                scale_val = 1.0 / scale_val
            
            conv_weight = model.get_tensor(conv_node.input_names[1]).to_numpy()
            conv_bias = np.zeros(conv_weight.shape[0]).astype(conv_weight.dtype)
            if len(conv_node.input_names) > 2:
                conv_bias_tensor = model.get_tensor(conv_node.input_names[2])
                conv_bias = conv_bias_tensor.to_numpy()
            new_conv_weight = conv_weight * scale_val
            new_conv_bias = conv_bias * scale_val

            proto_nodes = model.proto.graph.node
            try:
                idx = list(proto_nodes).index(node.proto)
            except ValueError:
                idx = None
            if idx is None:
                model.proto.graph.node.remove(node.proto)

            new_conv_weight_tensor = numpy_helper.from_array(new_conv_weight, name=self.get_name(model, node.name))
            new_conv_bias_tensor = numpy_helper.from_array(new_conv_bias, name=self.get_name(model, node.name))

            model.proto.graph.initializer.extend([new_conv_weight_tensor, new_conv_bias_tensor])

            new_conv_node = helper.make_node(
                'Conv',
                inputs=[conv_node.input_names[0], new_conv_weight_tensor.name, new_conv_bias_tensor.name],
                outputs=[node.output_names[0]]
            )

            # Insert at the original position so consumers appear after this node.
            if idx is not None:
                del proto_nodes[idx]
                proto_nodes.insert(idx, new_conv_node)
            else:
                proto_nodes.append(new_conv_node)

            self._fused_count += 1
        print(f"Fused {self._fused_count} Conv+Mul into Conv.")
        return OnnxModel(model.proto)




                
                
