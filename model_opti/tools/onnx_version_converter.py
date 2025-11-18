#!/usr/bin/env python3
import argparse

import onnx
from onnx.version_converter import convert_version


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output')
    parser.add_argument('--version', required=True, type=int)
    parser.add_argument('onnx_file')
    return parser.parse_args()


def main():
    options = parse_options()
    onnx_model = onnx.load(options.onnx_file)
    onnx_model = convert_version(onnx_model, options.version)
    if options.output:
        onnx.save(onnx_model, options.output)


if __name__ == "__main__":
    main()
