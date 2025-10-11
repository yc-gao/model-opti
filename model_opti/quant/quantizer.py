import torch
import torch.nn as nn
from torch.fx import Tracer, GraphModule
from torch.ao.quantization import FakeQuantize

from .qconfig_mapping import QconfigMapping

def _set_submodule(
        parent_module: nn.Module, target: str, module: nn.Module, strict: bool = False
    ) -> None:
        """
        reference to https://github.com/pytorch/pytorch/blob/de8d81275a3799fae09d5907cb984c71a9b7fe50/torch/nn/modules/module.py
        """
        if target == "":
            raise ValueError("Cannot set the submodule without a target name!")

        atoms: list[str] = target.split(".")
        if not isinstance(module, torch.nn.Module):
            raise ValueError(
                "`" + "module" + f"` is not an nn.Module, found {type(module)}"
            )
        if len(atoms) == 1:
            parent: torch.nn.Module = parent_module
        else:
            parent_key = ".".join(atoms[:-1])
            parent = parent_module.get_submodule(parent_key)

        if strict and not hasattr(parent, atoms[-1]):
            raise AttributeError(
                parent._get_name() + " has no attribute `" + atoms[-1] + "`"
            )
        if hasattr(parent, atoms[-1]):
            mod = getattr(parent, atoms[-1])
            if not isinstance(mod, torch.nn.Module):
                raise AttributeError("`" + atoms[-1] + "` is not an nn.Module")
        setattr(parent, atoms[-1], module)

def _trace_module(module: nn.Module, tracer: Tracer, concrete_args=None):
    graph = tracer.trace(module, concrete_args)
    name = (
        module.__class__.__name__ if isinstance(
            module, nn.Module) else module.__name__
    )
    return GraphModule(tracer.root, graph, name)


def _quantize_linearlike_module(module: nn.Module, module_name: str, qconfig, concrete_args=None):
    class QuantTracer(Tracer):
        def is_leaf_module(self, m: nn.Module, module_qualified_name: str):
            return False
    gm = _trace_module(module, QuantTracer(), concrete_args)

    for node in gm.graph.nodes:
        if node.op == 'call_function':
            # do quantize
            leading_op = module_name
            if output_qconfig := qconfig.get('output'):
                leading_op = f"{module_name}.output" if module_name else "output"
                output_fq: FakeQuantize = output_qconfig()
                output_fq.leading_op = leading_op
                gm.add_module("output_fq", output_fq)
                with gm.graph.inserting_after(node):
                    new_node = gm.graph.call_module("output_fq")
                    node.replace_all_uses_with(new_node)
                    new_node.insert_arg(0, node)

            if input_qconfig := qconfig.get('input'):
                input_node = node.args[0]
                input_fq: FakeQuantize = input_qconfig()
                input_fq.leading_op = leading_op
                gm.add_module("input_fq", input_fq)
                with gm.graph.inserting_before(node):
                    new_node = gm.graph.call_module("input_fq", (input_node,))
                    node.replace_input_with(input_node, new_node)

            if weight_qconfig := qconfig.get('weight'):
                weight_node = node.args[1]
                weight_fq: FakeQuantize = weight_qconfig()
                weight_fq.leading_op = leading_op
                gm.add_module("weight_fq", weight_fq)
                with gm.graph.inserting_before(node):
                    new_node = gm.graph.call_module(
                        "weight_fq", (weight_node,))
                    node.replace_input_with(weight_node, new_node)

            gm.graph.lint()
            return GraphModule(gm, gm.graph)
    raise RuntimeError()


def _eliminate_redundant_fq(gm: GraphModule):
    fq_union_set = {}
    for node in gm.graph.nodes:
        if node.op == 'call_module' and isinstance(gm.get_submodule(node.target), FakeQuantize):
            prev_node = node.args[0]
            if prev_node.op == 'call_module' and isinstance(gm.get_submodule(prev_node.target), FakeQuantize):
                fq_union_set[node] = fq_union_set[prev_node]
            else:
                fq_union_set[node] = node

    fq_set_mapping = {}
    for k, v in fq_union_set.items():
        if k not in fq_set_mapping:
            fq_set_mapping[k] = []
        fq_set_mapping[k].append(v)

    for fqs in fq_set_mapping.values():
        leading_fq = fqs[0]
        for fq in fqs[1:]:
            fq.replace_all_uses_with(leading_fq)

    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    return GraphModule(gm, gm.graph)


class QuantizerBase:
    quantize_func_mapping = {
        nn.Linear: _quantize_linearlike_module,
        nn.Conv1d: _quantize_linearlike_module,
        nn.Conv2d: _quantize_linearlike_module,
        nn.Conv3d: _quantize_linearlike_module,
        nn.ConvTranspose1d: _quantize_linearlike_module,
        nn.ConvTranspose2d: _quantize_linearlike_module,
        nn.ConvTranspose3d: _quantize_linearlike_module,
    }

    def quantize_module(self, module: nn.Module, module_name: str, qconfig_mapping, memo=None):
        memo = memo or set()
        if module_name in memo:
            return module
        memo.add(module_name)

        if qconfig := qconfig_mapping.query_qconfig(name=module_name, module=module):
            if hasattr(module, 'quantize'):
                return module.quantize(module, module_name, qconfig)
            return self.quantize_func_mapping[type(module)](module, module_name, qconfig)

        for name, child in module.named_children():
            submodule_name = (f"{module_name}." if module_name else "") + name
            new_child = self.quantize_module(child, submodule_name, qconfig_mapping, memo)
            if new_child is not child:
                _set_submodule(module, name, new_child)
        return module

    def legalize_fx(self, module: nn.Module, concrete_args=None):
        class QuantTracer(Tracer):
            def is_leaf_module(self, module: nn.Module, module_qualified_name: str):
                if isinstance(module, FakeQuantize):
                    return True
                return super().is_leaf_module(module, module_qualified_name)

        gm = _trace_module(module, QuantTracer(), concrete_args)

        gm = _eliminate_redundant_fq(gm)
        return gm

    def quantize_fx(self, module: nn.Module, qconfig_mapping, concrete_args=None):
        class QuantTracer(Tracer):
            def is_leaf_module(self, module: nn.Module, module_qualified_name: str):
                if isinstance(module, FakeQuantize):
                    return True
                return super().is_leaf_module(module, module_qualified_name)

        gm = _trace_module(module, QuantTracer(), concrete_args)

        for node in gm.graph.nodes:
            if node.op == 'call_function':
                if qconfig := qconfig_mapping.query_qconfig(name=node.name, node=node):
                    # TODO: impl
                    raise NotImplementedError()

        gm.graph.lint()
        return GraphModule(gm, gm.graph)

    def quantize(self, module: nn.Module, qconfig_mapping: QconfigMapping, *, fx_quant=True, concrete_args=None):
        module = self.quantize_module(module, "", qconfig_mapping)

        if fx_quant:
            module = self.quantize_fx(module, qconfig_mapping, concrete_args)
            module = self.legalize_fx(module, concrete_args)

        return module

    def convert(self, module: nn.Module):
        class _FakeQuantize(nn.Module):
            def __init__(self, fq) -> None:
                super().__init__()

                self.is_per_channel = fq.is_per_channel
                self.scale, self.zero_point = fq.scale, fq.zero_point
                self.ch_axis = fq.ch_axis if hasattr(fq, 'ch_axis') else -1
                self.quant_min = fq.activation_post_process.quant_min
                self.quant_max = fq.activation_post_process.quant_max

                self.fake_quant_enabled = fq.fake_quant_enabled[0].item() == 1

            def forward(self, X):
                if not self.fake_quant_enabled:
                    return X

                if self.is_per_channel:
                    X = torch.fake_quantize_per_channel_affine(
                        X,
                        self.scale,
                        self.zero_point,
                        self.ch_axis,
                        self.quant_min,
                        self.quant_max,
                    )
                else:
                    X = torch.fake_quantize_per_tensor_affine(
                        X,
                        self.scale,
                        self.zero_point,
                        self.quant_min,
                        self.quant_max,
                    )
                return X
        # modules = list(module.named_modules())
        for name, m in module.named_modules():
            if isinstance(m, FakeQuantize):
                # setattr(module, name, _FakeQuantize(m))
                _set_submodule(module, name, _FakeQuantize(m))
        return module

