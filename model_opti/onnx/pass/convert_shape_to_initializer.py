import numpy as np
from onnx import numpy_helper

from ..onnx_model import OnnxModel
from ..pass_registry import add_optimizer


@add_optimizer("convert-shape-to-initializer")
class _:
    def apply(self, model: OnnxModel):
        model_pb = model.proto

        for node in model.nodes:
            if node.op_type != 'shape':
                continue

            output_name, = node.output_names
            if output_name in model.output_names:
                continue

            output_vinfo = model.get_vinfo(output_name)
            if output_vinfo is None:
                continue

            if tensor_type := output_vinfo.type.HasField('tensor_type'):
                shape = [
                    x.dim_value
                    if x.HasField('dim_value') else -1
                    for x in tensor_type.shape.dim
                ]
                if any([x == -1 for x in shape]):
                    continue

                tensor = numpy_helper.from_array(
                    np.array(shape, dtype=np.int64),
                    output_name)
                model_pb.graph.initializer.append(tensor)

        model = OnnxModel(model_pb)
        model = model.extract(model.input_names, model.output_names)
        return model
