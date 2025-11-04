from functools import partial

import torch
import torch.nn as nn


def _is_per_channel(qscheme: "torch.qscheme") -> bool:
    return qscheme in [
        torch.per_channel_symmetric,
        torch.per_channel_affine,
        torch.per_channel_affine_float_qparams,
    ]


class FakeQuantize(nn.Module):
    def __init__(self, observer, **observer_kwargs) -> None:
        super().__init__()

        self.activation_post_process = observer(**observer_kwargs)

        self.quant_min = self.activation_post_process.quant_min
        self.quant_max = self.activation_post_process.quant_max
        self.dtype = self.activation_post_process.dtype
        self.qscheme = self.activation_post_process.qscheme
        self.ch_axis = (
            self.activation_post_process.ch_axis
            if hasattr(self.activation_post_process, "ch_axis")
            else -1
        )
        self.is_per_channel = _is_per_channel(self.qscheme)

        self.observer_enabled = True
        self.fake_quant_enabled = True

        self.register_buffer("scale", torch.tensor([1.0], dtype=torch.float))
        self.register_buffer("zero_point", torch.tensor([0], dtype=torch.int))

    def enable_observer(self):
        self.observer_enabled = True

    def disable_observer(self):
        self.observer_enabled = False

    def enable_fake_quant(self):
        self.fake_quant_enabled = True

    def disable_fake_quant(self):
        self.fake_quant_enabled = False

    def calculate_qparams(self):
        return self.activation_post_process.calculate_qparams()

    def forward(self, X):
        if self.observer_enabled:
            self.activation_post_process(X.detach())
            _scale, _zero_point = self.calculate_qparams()
            _scale, _zero_point = (
                _scale.to(self.scale.device),
                _zero_point.to(self.zero_point.device),
            )
            if self.scale.shape != _scale.shape:
                self.scale.resize_(_scale.shape)
                self.zero_point.resize_(_zero_point.shape)
            self.scale.copy_(_scale)
            self.zero_point.copy_(_zero_point)

        if self.fake_quant_enabled:
            if self.is_per_channel:
                Y = torch.fake_quantize_per_channel_affine(
                    X,
                    self.scale.float(),
                    self.zero_point,
                    self.ch_axis,
                    self.activation_post_process.quant_min,
                    self.activation_post_process.quant_max,
                )
            else:
                Y = torch.fake_quantize_per_tensor_affine(
                    X,
                    self.scale.float(),
                    self.zero_point,
                    self.activation_post_process.quant_min,
                    self.activation_post_process.quant_max,
                )
        return Y.to(X)

    @classmethod
    def with_args(cls, **kwargs):
        return partial(cls, **kwargs)
