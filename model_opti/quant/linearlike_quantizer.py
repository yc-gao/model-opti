import torch.nn as nn
from torch.fx import Tracer, GraphModule


class LinearLikeQuantizer:
    def __init__(self, qconfig) -> None:
        self.qconfig = qconfig

    def trace_module(self, module, **tracer_kwargs):
        class QuantTracer(Tracer):
            def is_leaf_module(self, m, module_qualified_name: str):
                return False

        tracer = QuantTracer(**tracer_kwargs)
        graph = tracer.trace(module)
        gm = GraphModule(tracer.root, graph, module.__class__.__name__)
        return gm

    def quantize_module(self, module, module_name, **tracer_kwargs):
        gm = self.trace_module(module, **tracer_kwargs)

        leading_op = f"{module_name}.output_fq" if module_name else "output_fq"

        input_qconfig = self.qconfig.get('input')
        weight_qconfig = self.qconfig.get('weight')
        output_qconfig = self.qconfig.get('output')
        for node in gm.graph.nodes:
            if node.op == 'placeholder' and input_qconfig:
                input_fq = input_qconfig()
                input_fq.leading_op = leading_op
                gm.add_module("input_fq", input_fq)
                with gm.graph.inserting_after(node):
                    new_node = gm.graph.call_module("input_fq")
                    node.replace_all_uses_with(new_node)
                    new_node.insert_arg(0, node)
            elif node.op == 'get_attr' and node.target == 'weight' and weight_qconfig:
                weight_fq = weight_qconfig()
                weight_fq.leading_op = leading_op
                gm.add_module("weight_fq", weight_fq)
                with gm.graph.inserting_after(node):
                    new_node = gm.graph.call_module("weight_fq")
                    node.replace_all_uses_with(new_node)
                    new_node.insert_arg(0, node)
            elif node.op == 'output':
                output_fq = output_qconfig() if output_qconfig else nn.Identity()
                output_fq.leading_op = leading_op
                gm.add_module("output_fq", output_fq)
                with gm.graph.inserting_before(node):
                    new_node = gm.graph.call_module("output_fq", node.args)
                    node.update_arg(0, new_node)

        gm.graph.lint()
        return GraphModule(gm, gm.graph)
