#!/usr/bin/env python3
import argparse

import torch
import torch.nn as nn
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

from model_opti.quant import TensorQuantize, QconfigMapping, ModuleQuantizer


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


def create_quantizer():
    qconfig_mapping = QconfigMapping()
    for conv in [nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d]:
        qconfig_mapping.set_module(
            conv,
            {
                'input': TensorQuantize.with_args(
                    observer=MinMaxObserver,
                    quant_min=-128,
                    quant_max=127,
                    dtype=torch.qint8,
                    qscheme=torch.per_tensor_symmetric,
                ),
                'weight': TensorQuantize.with_args(
                    observer=PerChannelMinMaxObserver,
                    quant_min=-128,
                    quant_max=127,
                    dtype=torch.qint8,
                    qscheme=torch.per_channel_symmetric,
                ),
            }
        )
    return qconfig_mapping


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', default="./output/demo.onnx")
    return parser.parse_args()


def main():
    options = parse_options()

    module = Demo()
    torch_inputs = (torch.rand(1, 3, 224, 224).half(),)
    module.half()

    qconfig_mapping = create_quantizer()
    quantizer = ModuleQuantizer()
    module = quantizer.quantize(module, qconfig_mapping)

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
