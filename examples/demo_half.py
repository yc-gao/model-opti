#!/usr/bin/env python3
import argparse

import torch
import torch.nn as nn
from model_opti.quant import TrtQuantizer


class Demo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3)
        self.bn = nn.BatchNorm2d(3)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default="./output/demo.onnx")
    return parser.parse_args()


def main():
    options = parse_options()

    module = Demo()
    torch_inputs = (torch.rand(1, 3, 224, 224).half(),)
    module.half()
    quantizer = TrtQuantizer()
    module = quantizer.quantize(module)

    # do calibration
    module(*torch_inputs)


    module = quantizer.convert(module)

    if options.output:
        torch.onnx.export(
            module,
            torch_inputs,
            options.output,
            input_names=["x"],
            output_names=["output"]
        )
        import onnx
        from onnx import shape_inference
        model = onnx.load(options.output)
        model = shape_inference.infer_shapes(model)
        from model_opti.onnx.onnx_fix import change_scale_to_fp16, remove_cast2fp16_after_dq
        model = change_scale_to_fp16(model)
        model = remove_cast2fp16_after_dq(model)

        onnx.save(model, options.output)
        import onnxruntime
        sess = onnxruntime.InferenceSession(options.output, providers=["CPUExecutionProvider"])
        sess.run(None, {"x": torch_inputs[0].numpy()})

if __name__ == "__main__":
    main()
