import torch
import torch.nn as nn
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

from .quantizer_base import QuantizerBase
from .qconfig_mapping import QconfigMapping
from .tensor_quantize import TensorQuantize


class TrtQuantizer(QuantizerBase):
    def quantize(self, module: nn.Module):
        qconfig_mapping = QconfigMapping()

        qconfig_mapping.set_module(
            nn.Linear,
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

        for conv in [nn.Conv1d, nn.Conv2d, nn.Conv3d]:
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

        return super().quantize(module, qconfig_mapping, fx_quant=False)
