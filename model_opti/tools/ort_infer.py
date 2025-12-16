#!/usr/bin/env python3
import os
import argparse

import onnx
import onnxruntime as ort
import numpy as np


class Config:
    def __init__(self, options):
        self.workdir = options.workdir
        self.input_dir = options.input_dir
        self.inputs = dict((
            input.split(':', maxsplit=1)
            for input in options.inputs
        ))
        self.output_dir = options.output_dir
        self.outputs = dict((
            input.split(':', maxsplit=1)
            for input in options.outputs
        ))
        self.model = options.model

    def get_model(self):
        if self.model:
            return self.model
        return os.path.join(self.workdir, 'model.onnx')

    def get_input(self, name):
        name = name.replace('/', '_')
        if ret := self.inputs.get(name):
            return ret
        return os.path.join(self.input_dir or self.workdir, f'{name}.npy')

    def get_output(self, name):
        name = name.replace('/', '_')
        if ret := self.outputs.get(name):
            return ret
        return os.path.join(self.output_dir or self.workdir, f'{name}.npy')

    def get_dtype(self, ort_type):
        dtype_mapping = {
            'tensor(float)': np.float32
        }
        return dtype_mapping[ort_type]


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-w', '--workdir')

    parser.add_argument('--input', dest='inputs', action='append', default=[])
    parser.add_argument('--input-dir')

    parser.add_argument('--output', dest='outputs',
                        action='append', default=[])
    parser.add_argument('--output-dir')

    parser.add_argument('-m', '--model')

    return Config(parser.parse_args())


def main():
    cfg = parse_options()

    ort_sess = ort.InferenceSession(
        cfg.get_model(),
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )
    inputs = {
        inode.name: np.fromfile(
            cfg.get_input(inode.name),
            dtype=cfg.get_dtype(inode.type)
        ).reshape(inode.shape)
        for inode in ort_sess.get_inputs()
    }
    outputs = ort_sess.run(None, inputs)

    for onode, output in zip(ort_sess.get_outputs(), outputs):
        if output_file := cfg.get_output(onode.name):
            output.tofile(output_file)


if __name__ == "__main__":
    main()
