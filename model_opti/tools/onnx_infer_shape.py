#!/usr/bin/env python3
import argparse

from model_opti.onnx import OnnxModel


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output')
    parser.add_argument('onnx_file')
    return parser.parse_args()


def main():
    options = parse_options()
    onnx_model = OnnxModel.from_file(options.onnx_file, True)
    if options.output:
        onnx_model.to_file(options.output)


if __name__ == "__main__":
    main()
