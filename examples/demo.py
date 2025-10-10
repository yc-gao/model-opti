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
    parser.add_argument('-o', '--output')
    return parser.parse_args()


def main():
    options = parse_options()

    module = Demo()
    torch_inputs = (torch.rand(1, 3, 224, 224),)

    quantizer = TrtQuantizer()
    module = quantizer.quantize(module)

    # do calibration
    module(*torch_inputs)


    module = quantizer.convert(module)

    if options.output:
        torch.onnx.export(
            module,
            torch_inputs,
            options.output
        )


if __name__ == "__main__":
    main()
