#!/usr/bin/env python3
import argparse

from model_opti.onnx import OnnxModel


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ls-op', action='store_true')
    parser.add_argument('--ls-tensor', action='store_true')
    parser.add_argument('onnx_file')
    return parser.parse_args()


def main():
    options = parse_options()
    onnx_model = OnnxModel.from_file(options.onnx_file, True)

    if options.ls_tensor:
        for tensor in onnx_model.tensors:
            print(f"{tensor.name}:{tensor.shape}:{tensor.data_type}")

    if options.ls_op:
        for node in onnx_model.nodes:
            print(f"{node.name}:{node.op_type}")


if __name__ == "__main__":
    main()
