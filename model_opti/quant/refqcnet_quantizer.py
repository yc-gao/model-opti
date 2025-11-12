import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional
from .tensor_quantize import TensorQuantize
from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver
from torch.fx import Tracer, GraphModule

from .quantizer_base import QuantizerBase
from .qconfig_mapping import QconfigMapping
from torch.ao.quantization import QConfig


def _trace_module(module: nn.Module, tracer: Tracer, concrete_args=None):
    graph = tracer.trace(module, concrete_args)
    name = (
        module.__class__.__name__ if isinstance(
            module, nn.Module) else module.__name__
    )
    return GraphModule(tracer.root, graph, name)


class RefqcnetQuantizer(QuantizerBase):
    def quantize(self,
                 module: nn.Module,
                 target_module: nn.Module,
                 target_names: List[str],
                 input_examples: tuple = None,
                 quantization_config: Optional[Dict[str, Any]] = None,
                 exclude_names: List[str] = None,
                 custom_module: List[nn.Module] = None,
                 concrete_args=None,
                 fx_quant=False
                 ):
        if quantization_config is None:
            quantization_config = {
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
                )
            }
        all_module_names = [name for name, _ in module.named_modules()]
        modules_to_quantize = set()
        for target_name in target_names:
            if target_name in all_module_names:
                modules_to_quantize.add(target_name)
            else:
                for module_name in all_module_names:
                    if module_name.startswith(target_name + '.'):
                        modules_to_quantize.add(module_name)

        if exclude_names:
            for exclude_name in exclude_names:
                modules_to_quantize.discard(exclude_name)
                modules_to_quantize = {
                    name for name in modules_to_quantize if not name.startswith(exclude_name + '.')}

        qconfig_mapping = QconfigMapping()

        for module_name in modules_to_quantize:
            qconfig_mapping.set_name(module_name, quantization_config)

        if fx_quant:
            quantization_config = QConfig(
                activation=TensorQuantize.with_args(
                    observer=MinMaxObserver,
                    quant_min=-128,
                    quant_max=127,
                    dtype=torch.qint8,
                    qscheme=torch.per_tensor_symmetric,
                ),
                weight=TensorQuantize.with_args(
                    observer=PerChannelMinMaxObserver,
                    quant_min=-128,
                    quant_max=127,
                    dtype=torch.qint8,
                    qscheme=torch.per_channel_symmetric,
                )
            )

            class QuantTracer(Tracer):
                def __init__(self):
                    super().__init__()
                    self.record_module_stack = True

                def is_leaf_module(self, module: nn.Module, module_qualified_name: str):
                    if isinstance(module, TensorQuantize):
                        return True
                    if hasattr(module, "quantize"):
                        return True
                    if custom_module is not None:
                        for c_module in custom_module:
                            if isinstance(module, type(c_module)):
                                return True
                    return super().is_leaf_module(module, module_qualified_name)
            gm = _trace_module(module, QuantTracer(), concrete_args)
            for tgt_module in target_module:
                for node in gm.graph.nodes:
                    if node.op == "call_function":
                        module_stack = node.meta.get("nn_module_stack", {})
                        if any(tgt_module in k for k in module_stack.keys()):
                            qconfig_mapping.set_name(
                                node.name, quantization_config)

        return super().quantize(module, qconfig_mapping, fx_quant=fx_quant, custom_module=custom_module, concrete_args=concrete_args)
