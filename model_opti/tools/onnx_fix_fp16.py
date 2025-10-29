import onnx
import numpy as np
from onnx import TensorProto,numpy_helper
import argparse


def remove_cast2fp16_after_dq(model : onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph
    node_map = {n.name : n for n in graph.node}
    consumer_map = {}
    for node in graph.node:
        for idx,inp in enumerate(node.input):
            consumer_map.setdefault(inp, []).append((node,idx))
    cast_remove = []
    dq_out_to_fix = set()
    for dq_node in [n for n in graph.node if n.op_type == "DequantizeLinear"]:
        dq_out = dq_node.output[0]
        consumers = consumer_map.get(dq_out,[])
        for node, idx in consumers:
            if node.op_type == "Cast":
                cast_attr = {a.name : a for a in node.attribute}
                to_type = cast_attr.get("to").i
                if to_type == TensorProto.FLOAT16:
                    dq_out_to_fix.add(dq_out)
                    cast_remove.append(node)
                    cast_out = node.output[0]
                    for down_node, in_idx in consumer_map.get(cast_out, []):
                        down_node.input[in_idx] = dq_out
    for node in cast_remove:
        graph.node.remove(node)
    print("removed cast node cout:", len(cast_remove))
    value_info_map = {vi.name : vi for vi in graph.value_info}
    for tensor_name in dq_out_to_fix:
        if tensor_name in value_info_map:
            value_info_map[tensor_name].type.tensor_type.elem_type = TensorProto.FLOAT16
        for out in graph.output:
            if out.name == tensor_name:
                out.type.tensor_type.elem_type = TensorProto.FLOAT16
    new_model = onnx.helper.make_model(graph,producer_name="opt", opset_imports = model.opset_import)
    onnx.checker.check_model(new_model)
    return new_model

def change_scale_to_fp16(model):
    graph = model.graph
    # 记录 scale 名称（QuantizeLinear 的第二个输入）
    quant_node = ['QuantizeLinear', 'DequantizeLinear']
    scale_names = []
    for node in graph.node:
        if node.op_type in quant_node and len(node.input) >= 2:
            scale_names.append(node.input[1])

    print(f"Found {len(scale_names)} QuantizeLinear scales.")

    # ---- Step 1: 修改 initializer 中的 scale ----
    converted_init = 0
    for init in list(graph.initializer):
        if init.name in scale_names:
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float32:  # 仅转换 float32 的
                arr_fp16 = arr.astype(np.float16)
                new_init = numpy_helper.from_array(arr_fp16, name=init.name)
                graph.initializer.remove(init)
                graph.initializer.append(new_init)
                converted_init += 1
    print(f"Converted {converted_init} initializer scale -> fp16")

    # ---- Step 2: 修改 Constant 节点输出 scale ----
    converted_const = 0
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) > 0:
            if node.output[0] in scale_names:
                for attr in node.attribute:
                    if attr.HasField("t"):
                        arr = numpy_helper.to_array(attr.t)
                        if arr.dtype == np.float32:
                            arr_fp16 = arr.astype(np.float16)
                            attr.t.CopyFrom(numpy_helper.from_array(arr_fp16))
                            converted_const += 1
    print(f"Converted {converted_const} Constant scale -> fp16")
    # ---- Step 3: 修改 Identity 节点输出 scale ----
    converted_identity = 0
    for val in graph.value_info:
        if val.name in scale_names:
            val.type.tensor_type.elem_type = TensorProto.FLOAT16
            converted_identity +=1
    print(f"Converted {converted_identity} converted_identity -> fp16")
    return model

def parse_args():
    parser = argparse.ArgumentParser(description='This tool fixes ONNX model issues.')
    parser.add_argument('-i', '--input', required=True, help='input onnx file path')
    parser.add_argument('-o', '--output', required=True, help='output onnx file path')
    return parser.parse_args()

def main():
    args = parse_args()
    model = onnx.load(args.input)
    model = onnx.version_converter.convert_version(model, target_version=19)
    model = change_scale_to_fp16(model)
    model = remove_cast2fp16_after_dq(model)
    model.opset_import[0].version = 19
    onnx.save(model, args.output)
    # import onnxruntime
    # onnxruntime.InferenceSession(args.output, providers=["CPUExecutionProvider"])

if __name__ == "__main__":
    main()