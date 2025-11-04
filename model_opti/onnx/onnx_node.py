from onnx import NodeProto, AttributeProto

from .onnx_tensor import OnnxTensor


def _parse_attribute_value(attribute: AttributeProto):
    if attribute.HasField('i'):
        value = attribute.i
    elif attribute.HasField('f'):
        value = attribute.f
    elif attribute.HasField('s'):
        value = str(attribute.s, 'utf-8')
    elif attribute.HasField('t'):
        value = OnnxTensor(attribute.t)
    elif attribute.ints:
        value = tuple(attribute.ints)
    elif attribute.floats:
        value = tuple(attribute.floats)
    elif attribute.strings:
        value = tuple(str(s, 'utf-8') for s in attribute.strings)
    elif attribute.tensors:
        value = tuple(OnnxTensor(t) for t in attribute.tensors)
    else:
        value = attribute
    return value


class OnnxNode:
    def __init__(self, node_pb: NodeProto) -> None:
        self._node_pb = node_pb

        self._name2attr = {
            attr.name: _parse_attribute_value(attr)
            for attr in self._node_pb.attribute
        }

    @property
    def proto(self):
        return self._node_pb

    @property
    def name(self):
        return self._node_pb.name

    @property
    def op_type(self):
        return self._node_pb.op_type

    @property
    def domain(self):
        return self._node_pb.domain

    @property
    def input_names(self):
        return tuple(x for x in self._node_pb.input)

    @property
    def output_names(self):
        return tuple(x for x in self._node_pb.output)

    def get_attribute(self, name, val=None):
        return self._name2attr.get(name, val)
