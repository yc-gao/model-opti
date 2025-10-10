#!/usr/bin/env python3
import argparse

import torch
import torchvision.models as models

import modelopt.torch.quantization as mtq


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--save-model')
    return parser.parse_args()


def main():
    options = parse_options()

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model_inputs = (torch.rand(options.batch_size, 3, 224, 224),)

    def calibrate(m):
        m.eval()
        with torch.no_grad():
            m(*model_inputs)

    quant_cfg = mtq.INT8_DEFAULT_CFG
    model = mtq.quantize(model, quant_cfg, calibrate)

    if options.save_model:
        torch.onnx.export(
            model,
            (torch.rand(options.batch_size, 3, 224, 224),),
            options.save_model
        )


if __name__ == "__main__":
    main()
