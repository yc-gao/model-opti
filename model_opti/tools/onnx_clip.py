#!/usr/bin/env python3
import argparse

from model_opti.onnx import OnnxModel


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output')
    parser.add_argument('--input_name', dest='input_names',
                        default=[], action='append')
    parser.add_argument('--output_name', dest='output_names',
                        default=[], action='append')
    parser.add_argument('onnx_file')
    return parser.parse_args()


def main():
    options = parse_options()
    onnx_model = OnnxModel.from_file(options.onnx_file, True)
    if options.output:
        onnx_model.extract(options.input_names,
                           options.output_names).to_file(options.output)


if __name__ == "__main__":
    main()
