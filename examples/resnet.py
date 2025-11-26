#!/usr/bin/env python3
import argparse

import torch
import torch.nn as nn
import torchvision.models as models
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

from model_opti.quant import TensorQuantize, QconfigMapping, ModuleQuantizer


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
    parser.add_argument('-o', '--output')
    return parser.parse_args()


def main():
    options = parse_options()

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model_inputs = (torch.rand(1, 3, 224, 224),)

    qconfig_mapping = create_quantizer()
    quantizer = ModuleQuantizer()
    model = quantizer.quantize(model, qconfig_mapping)

    model(*model_inputs)

    model = quantizer.convert(model)

    if options.output:
        torch.onnx.export(
            model,
            model_inputs,
            options.output
        )


if __name__ == "__main__":
    main()
