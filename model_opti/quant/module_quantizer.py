import torch.nn as nn
from torch.fx import Tracer, GraphModule

from .tensor_quantizer import TensorQuantize
from .linearlike_quantizer import LinearLikeQuantizer
from .fx_pass import GraphModuleExpander, EliminateRedundantFqPass


class ModuleQuantizer:
    _quantizer_mapping = {
        nn.Linear: LinearLikeQuantizer,
        nn.Conv1d: LinearLikeQuantizer,
        nn.Conv2d: LinearLikeQuantizer,
        nn.Conv3d: LinearLikeQuantizer,
    }

    def quantize_module(self, module, qconfig_mapping, module_name='', memo=None):
        memo = memo or set()
        if module_name in memo:
            return module
        memo.add(module_name)

        if hasattr(module, 'quantize_module'):
            return module.quantize_module(module, qconfig_mapping, module_name, memo)
        elif qconfig := qconfig_mapping.query_qconfig(name=module_name, module=module):
            return self._quantizer_mapping[type(module)](qconfig).quantize_module(module, module_name)

        for name, child in module.named_children():
            submodule_name = (f"{module_name}." if module_name else "") + name
            new_child = self.quantize_module(
                child, qconfig_mapping, submodule_name, memo)
            if new_child is not child:
                setattr(module, name, new_child)
        return module

    def trace_fx(self, module, *, concrete_args=None, leaf_modules=tuple(), module_args={}, **kwargs):
        def expand_fx_module(module, module_name='', memo=None):
            memo = memo or set()
            if module_name in memo:
                return module
            memo.add(module_name)

            if hasattr(module, 'trace_fx'):
                return module.trace_fx(concrete_args=module_args.get(module_name))

            for name, child in module.named_children():
                submodule_name = (
                    f"{module_name}." if module_name else "") + name
                new_child = expand_fx_module(child, submodule_name, memo)
                if new_child is not child:
                    setattr(module, name, new_child)
            return module
        module = expand_fx_module(module)

        class QuantTracer(Tracer):
            def is_leaf_module(self, m, module_qualified_name: str):
                if isinstance(m, leaf_modules):
                    return True
                if isinstance(m, GraphModule):
                    return True
                return super().is_leaf_module(m, module_qualified_name)
        tracer = QuantTracer()
        graph = tracer.trace(module, concrete_args)
        gm = GraphModule(tracer.root, graph, module.__class__.__name__)

        gm = GraphModuleExpander().transform(gm)
        return gm

    def quantize_fx(self, gm, qconfig_mapping):
        return gm

    def legalize_fx(self, gm):
        gm = EliminateRedundantFqPass(TensorQuantize).transform(gm)
        return gm

    def quantize(self, module, qconfig_mapping, *, fx_quant=True, **tracer_kwargs):
        module = self.quantize_module(module, qconfig_mapping)

        if fx_quant:
            module = self.trace_fx(module, **tracer_kwargs)
            module = self.quantize_fx(module, qconfig_mapping)
            module = self.legalize_fx(module)

        return module

    def convert(self, module):
        for m in module.modules():
            if isinstance(m, TensorQuantize):
                m.disable_observer()
        return module
