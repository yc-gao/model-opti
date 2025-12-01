from onnx import numpy_helper

from ..onnx_model import OnnxModel
from .pass_registry import add_optimizer


@add_optimizer("eliminate-tensor-quantize")
class EliminateTensorQuantize:
    def apply(self, model: OnnxModel):
        q_nodes = [
            node
            for node in model.nodes
            if node.op_type == 'QuantizeLinear'
            and model.get_tensor(node.input_names[0])
        ]
        new_model = model.extract(
            [],
            [
                node.output_names[0] for node in q_nodes
            ]
        )

        import onnxruntime as ort
        sess = ort.InferenceSession(
            new_model.proto.SerializeToString(),
            providers=[
                x for x in ['CUDAExecutionProvider', 'CPUExecutionProvider']
                if x in ort.get_available_providers()
            ])
        outputs = sess.run(None, {})
        for output_node, val in zip(sess.get_outputs(), outputs):
            model.proto.graph.initializer.append(
                numpy_helper.from_array(val, output_node.name))

        for node in q_nodes:
            model.proto.graph.node.remove(node.proto)
        return model.extract(model.input_names, model.output_names)
