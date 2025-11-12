import copy
from typing import List
import torch
import torch.nn as nn
from torch.fx import Tracer, GraphModule
from .tensor_quantize import TensorQuantize
import torch.fx as fx
import torch.nn.functional as F
import operator
from .qconfig_mapping import QconfigMapping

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
                output_fq: TensorQuantize = output_qconfig()
                output_fq.leading_op = leading_op
                gm.add_module("output_fq", output_fq)
                with gm.graph.inserting_after(node):
                    new_node = gm.graph.call_module("output_fq")
                    node.replace_all_uses_with(new_node)
                    new_node.insert_arg(0, node)

            if input_qconfig := qconfig.get('input'):
                input_node = node.args[0]
                input_fq: TensorQuantize = input_qconfig()
                input_fq.leading_op = leading_op
                gm.add_module("input_fq", input_fq)
                with gm.graph.inserting_before(node):
                    new_node = gm.graph.call_module("input_fq", (input_node,))
                    node.replace_input_with(input_node, new_node)

            if weight_qconfig := qconfig.get('weight'):
                weight_node = node.args[1]
                weight_fq: TensorQuantize = weight_qconfig()
                weight_fq.leading_op = leading_op
                gm.add_module("weight_fq", weight_fq)
                with gm.graph.inserting_before(node):
                    new_node = gm.graph.call_module(
                        "weight_fq", (weight_node,))
                    node.replace_input_with(weight_node, new_node)

            gm.graph.lint()
            return GraphModule(gm, gm.graph)
    raise RuntimeError()


def _to_fakequant_instance(qconfig_activation):
    """
    Accept:
      - a TensorQuantize instance -> return it
      - a callable factory/class (e.g. TensorQuantize.with_args(...)) -> call it and expect TensorQuantize instance
    Raise TypeError otherwise.
    """
    # already an instance
    if isinstance(qconfig_activation, TensorQuantize):
        return qconfig_activation
    # factory or class - call it
    if callable(qconfig_activation):
        inst = qconfig_activation()
        if not isinstance(inst, TensorQuantize):
            raise TypeError(f"Factory did not return TensorQuantize instance, got {type(inst)}")
        return inst
    raise TypeError(f"Unsupported qconfig activation/weight type: {type(qconfig_activation)}")

def _quantize_fx_call_function_node(gm: fx.GraphModule, node, qconfig):
        """
        对 GraphModule 中 op 为 call_function 的节点进行量化处理：
        1. 通过 qconfig_mapping 获取 qconfig
        2. 对需要量化的函数插入 TensorQuantize 节点
        """
        # 定义需要量化处理的函数（可根据需求扩展）
        # QUANTIZABLE_FUNCTIONS = {
        #     torch.relu, F.relu6, 
        #     torch.add, torch.matmul,   
        #     torch.cat,               
        #     torch.sigmoid            
        # }
        QUANTIZABLE_FUNCTIONS = {
            torch.add, operator.add
        }

     
        if node.target not in QUANTIZABLE_FUNCTIONS:
            return  gm# 跳过不需要量化的函数
        # --------------------------
        # 步骤1：创建 TensorQuantize 模块
        # --------------------------
        # 从 qconfig 中获取激活量化配置（通常用 activation 配置）
        if not hasattr(qconfig, "activation") or not hasattr(qconfig, "weight"):
            raise TypeError(f"Expected QConfig-like object with activation/weight, got {type(qconfig)}")
        
        activation_fq = _to_fakequant_instance(qconfig.activation)
        if not isinstance(activation_fq, TensorQuantize):
            raise TypeError("qconfig.activation() must produce TensorQuantize instance")

        # 为避免命名冲突，生成唯一名称
        base_name = f"fake_quant_{node.name}"
        name = base_name
        idx = 0
        while hasattr(gm, name):
            idx += 1
            name = f"{base_name}_{idx}"
       
        if callable(qconfig.activation):
            fq_instance = qconfig.activation()
        else:
            fq_instance = copy.deepcopy(activation_fq)

        # 将 TensorQuantize 模块添加到 GraphModule 中
        gm.add_submodule(name, fq_instance)

        # --------------------------
        # 步骤2：修改计算图，插入 TensorQuantize 节点
        # --------------------------
        # 原节点：input -> node（函数调用）-> output
        # 插入后：input -> node -> fake_quant_node -> output

        # 创建调用 TensorQuantize 模块的节点
        with gm.graph.inserting_after(node):
            # 调用 fake_quant 模块的 forward 方法，输入为原节点的输出
            fake_quant_node = gm.graph.call_module(
                name,  # 模块名称
                args=(node,),     # 输入是原函数节点的输出
            )

        # 将原节点的所有下游依赖替换为 fake_quant_node（即下游节点使用量化后的值）
        node.replace_all_uses_with(fake_quant_node)
        # 恢复 fake_quant_node 对原节点的依赖（保持输入正确）
        fake_quant_node.args = (node,)

        # 重新编译图，使修改生效
        gm.graph.lint()  # 检查图的一致性
        gm.recompile()
        return gm


def _eliminate_redundant_fq(gm: GraphModule):
    fq_union_set = {}
    for node in gm.graph.nodes:
        if node.op == 'call_module' and isinstance(gm.get_submodule(node.target), TensorQuantize):
            prev_node = node.args[0]
            if prev_node.op == 'call_module' and isinstance(gm.get_submodule(prev_node.target), TensorQuantize):
                fq_union_set[node] = fq_union_set[prev_node]
            else:
                fq_union_set[node] = node

    for k, v in fq_union_set.items():
        if k is not v:
            k.replace_all_uses_with(v)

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

    def quantize_module(self, qconfig_mapping, module: nn.Module, module_name: str = "", memo=None):
        memo = memo or set()
        if module_name in memo:
            return module
        memo.add(module_name)

        # for no torch.fx module, define quantize fn recursively
        if hasattr(module, "quantize"):
            # quantize maybe class function, pass current module
            return module.quantize(qconfig_mapping, module, module_name, memo)
        elif qconfig := qconfig_mapping.query_qconfig(name=module_name, module=module):
            return self.quantize_func_mapping[type(module)](module, module_name, qconfig)

        for name, child in module.named_children():
            submodule_name = (f"{module_name}." if module_name else "") + name
            new_child = self.quantize_module(
                qconfig_mapping, child, submodule_name, memo)
            if new_child is not child:
                setattr(module, name, new_child)
        return module

    def trace_fx(self, module: nn.Module, concrete_args=None, custom_module: List[nn.Module] = None,):
        class QuantTracer(Tracer):
            def is_leaf_module(self, module: nn.Module, module_qualified_name: str):
                if isinstance(module, TensorQuantize):
                    return True
                for c_module in custom_module:
                    if isinstance(module, type(c_module)):
                        return True

                return super().is_leaf_module(module, module_qualified_name)
        return _trace_module(module, QuantTracer(), concrete_args)


    def legalize_fx(self, gm: GraphModule):
        gm = _eliminate_redundant_fq(gm)
        return gm

    def quantize_fx(self, qconfig_mapping, gm: GraphModule):
        for node in gm.graph.nodes:
            if node.op == 'call_function':
                if qconfig := qconfig_mapping.query_qconfig(name=node.name, node=node):
                    # TODO: impl
                    _quantize_fx_call_function_node(gm, node, qconfig)
                    # raise NotImplementedError()

        gm.graph.lint()
        return GraphModule(gm, gm.graph)
    

    def quantize(self, module: nn.Module, qconfig_mapping: QconfigMapping, *, custom_module: List[nn.Module] = None, fx_quant=True, concrete_args=None):
        module = self.quantize_module(qconfig_mapping, module)

        if fx_quant:
            module = self.trace_fx(module, concrete_args, custom_module)
            module = self.quantize_fx(qconfig_mapping, module)
            module = self.legalize_fx(module)

        return module

    def convert(self, module: nn.Module):
        for m in module.modules():
            if isinstance(m, TensorQuantize):
                m.disable_observer()
        return module
