import itertools
import copy
import torch
import torch.nn as nn

from .tensor_quantize import TensorQuantize
from tqdm import tqdm
import torch.fx as fx
from torch.fx import GraphModule


class _TensorQuantizeGroup:
    def __init__(self, all_fqs) -> None:
        self._all_fqs = all_fqs

    def __getitem__(self, idx):
        return self._all_fqs[idx]

    def fqs(self):
        for fq in self._all_fqs:
            yield fq

    def disable_observer(self):
        for fq in self._all_fqs:
            fq.disable_observer()

    def enable_observer(self):
        for fq in self._all_fqs:
            fq.enable_observer()

    def disable_fake_quant(self):
        for fq in self._all_fqs:
            fq.disable_fake_quant()

    def enable_fake_quant(self):
        for fq in self._all_fqs:
            fq.enable_fake_quant()

    def disable(self):
        self.disable_observer()
        self.disable_fake_quant()

    def enable(self):
        self.enable_observer()
        self.enable_fake_quant()


def _wrap_module_inputs(data):
    if isinstance(data, (tuple, list)):
        return data, {}
    if isinstance(data, dict):
        return tuple(), data
    return (data,), {}


def graphwise_analysis(module: nn.Module, metric, calib_dataloader=[], val_dataloader=[], transform=lambda x: x):
    fqs = _TensorQuantizeGroup([
        m for m in module.modules()
        if isinstance(m, TensorQuantize) and m.fake_quant_enabled and m.observer_enabled
    ])
    fq_groups = {
        k: _TensorQuantizeGroup(tuple(v))
        for k, v in itertools.groupby(fqs.fqs(), lambda fq: fq.leading_op)
    }

    fqs.disable()
    for key, group in tqdm(fq_groups.items(), desc="GraphWise Analysis"):
        # do calibration
        group.enable()
        for data in calib_dataloader:
            data = transform(data)
            args, kwargs = _wrap_module_inputs(data)
            module(*args, **kwargs)
        group.disable()

        # do val
        with metric.new_session(name=key, payload={"fq_group": group}) as sess:
            for data in val_dataloader:
                data = transform(data)
                args, kwargs = _wrap_module_inputs(data)
                y_orig = module(*args, **kwargs)

                group.enable_fake_quant()
                y_fq = module(*args, **kwargs)
                group.disable_fake_quant()
                sess.update(
                    y_orig if isinstance(y_orig, (tuple, list)) else (y_orig,),
                    y_fq if isinstance(y_fq, (tuple, list)) else (y_fq,),
                )

    fqs.enable()


def _detach_output(out):
    if isinstance(out, torch.Tensor):
        return out.detach().cpu()
    elif isinstance(out, (tuple, list)):
        return [_detach_output(o) for o in out]
    elif isinstance(out, dict):
        return {k: _detach_output(v) for k, v in out.items()}
    else:
        return out


def _save_fwd_output(output_dict, name):
    def hook(module, input, output):
        output_dict[name] = _detach_output(output)
    return hook


def _register_layerwise_hook(model: nn.Module, output_dict, prefix=""):
    handles = []
    visited = set()
    fqs = []

    # 找出所有含 TensorQuantize 的 module
    fq_modules = []
    for name, module in model.named_modules():
        if any(isinstance(m, TensorQuantize) for m in module.modules()) and not isinstance(module, TensorQuantize):
            fq_modules.append((name, module))

    for name, module in fq_modules:
        # 找最靠近自己的父 module，也含 TensorQuantize 的
        split_name = name.split('.')
        parent_name = None
        for i in reversed(range(1, len(split_name))):
            parent = model
            for p in split_name[:i]:
                parent = getattr(parent, p)
            if any(isinstance(m, TensorQuantize) for m in parent.modules()) and parent is not module:
                parent_name = '.'.join(split_name[:i])
                break

        # 挂 hook 在自己或者最靠近父 module
        hook_name = parent_name if parent_name else name
        if hook_name not in visited:
            h = module.register_forward_hook(
                _save_fwd_output(output_dict, prefix + hook_name))
            fqs.append((name, module))
            handles.append(h)
            visited.add(hook_name)

    return handles, fqs


def _register_quantized_layer_hook(model: nn.Module, output_dict, prefix=""):
    handles = []
    fqs = []
    for name, module in model.named_modules():
        has_fq = any(isinstance(m, TensorQuantize) for m in module.modules())
        if has_fq:
            h = module.register_forward_hook(
                _save_fwd_output(output_dict, prefix + name))
            handles.append(h)
            if isinstance(module, TensorQuantize) and module.fake_quant_enabled[0] == 1:
                fqs.append((name, module))
    # fqs = _TensorQuantizeGroup(fqs)
    return handles, fqs


def _collect_graph_fakequants(graph_module: fx.GraphModule):
    """收集GraphModule中所有fake_quant相关节点"""
    fakequant_nodes = []
    for node in graph_module.graph.nodes:
        if "fake_quant" in node.name or node.target in (torch.quantize_per_tensor, torch.dequantize, torch.quantize_per_channel):
            # 解析节点所属层（假设节点名称包含层路径，如"layer1.0.fake_quant_0"）
            layer_name = ".".join(node.name.split(
                ".")[:-1]) if "." in node.name else node.name
            fakequant_nodes.append((node, layer_name))
    return fakequant_nodes


def _dynamic_control_graph_fakequants(graph_module: fx.GraphModule, fakequant_nodes, keep_layers: list):
    """动态保留GraphModule中指定层的fake_quant节点"""
    graph = graph_module.graph
    # 先备份原图（避免多次修改导致结构混乱）
    original_graph = copy.deepcopy(graph_module.graph)

    for node, layer_name in fakequant_nodes:
        is_kept = any(layer_name.startswith(keep_layer)
                      for keep_layer in keep_layers)
        # print("is_kept: ", is_kept, " layer_name: ", layer_name)
        if not is_kept:
            # 禁用：用输入直接替换输出（跳过量化操作）
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)

    graph_module.recompile()  # 重新编译图
    return graph_module, original_graph  # 返回修改后的图和原图（用于恢复）


def layerwise_analysis(module: nn.Module, metric, val_dataloader=[], transform=lambda x: x):
    y_orig, y_fq = {}, {}

    handles_float, _ = _register_layerwise_hook(module, y_orig, prefix="")
    handles_quant, fqs = _register_layerwise_hook(module, y_fq, prefix="")
    fq_layers = _collect_graph_fakequants(module)

    for key, fq_layer in tqdm(enumerate(fq_layers), total=len(fq_layers), desc="Layerwise Analysis"):
        with metric.new_session(name=key, payload={"fq_layer": fq_layer[1]}) as sess:
            for data in val_dataloader:
                data = transform(data)
                args, kwargs = _wrap_module_inputs(data)
                with torch.no_grad():
                    graph, origin_graph = _dynamic_control_graph_fakequants(
                        GraphModule(module, module.graph), fq_layers, keep_layers="")
                    origin_model_output = graph(*args, **kwargs)

                    graph, origin_graph = _dynamic_control_graph_fakequants(
                        GraphModule(module, module.graph), fq_layers, keep_layers={fq_layer[1]})
                    quantized_model_output = graph(*args, **kwargs)
                for key in y_fq.keys():
                    if key in y_orig.keys() and key in y_fq.keys():
                        y_orig_temp = y_orig[key] if isinstance(
                            y_orig[key], (tuple, list)) else (y_orig[key],)
                        y_fq_temp = y_fq[key] if isinstance(
                            y_fq[key], (tuple, list)) else (y_fq[key],)

                        y_orig_temp = [
                            x for x in y_orig_temp if isinstance(x, torch.Tensor)]
                        y_fq_temp = [
                            x for x in y_fq_temp if isinstance(x, torch.Tensor)]
                        if len(y_orig_temp) != 0 and len(y_fq_temp) != 0:
                            y_orig_temp = y_orig_temp[0]
                            y_fq_temp = y_fq_temp[0]
                            with metric.new_session(name=key) as sess:
                                sess.update(y_orig_temp, y_fq_temp)

    for h in handles_float:
        h.remove()
    for h in handles_quant:
        h.remove()
