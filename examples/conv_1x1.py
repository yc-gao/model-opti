#!/usr/bin/env python3
import argparse

import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1x1 = nn.Conv2d(3, 64, 1)

    def forward(self, x):
        x = self.conv1x1(x)
        return x


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output')
    return parser.parse_args()


def main():
    options = parse_options()

    model = Demo()
    model_inputs = (torch.rand(1, 3, 224, 224),)

    if options.output:
        torch.onnx.export(
            model,
            model_inputs,
            options.output
        )


if __name__ == "__main__":
    main()
