from torch.fx import GraphModule


class EliminateRedundantFqPass:
    def __init__(self, fq_cls) -> None:
        self.fq_cls = fq_cls

    def transform(self, gm):
        fq_union_set = {}
        for node in gm.graph.nodes:
            if node.op == 'call_module' and isinstance(gm.get_submodule(node.target), self.fq_cls):
                prev_node = node.args[0]
                if prev_node.op == 'call_module' and isinstance(gm.get_submodule(prev_node.target), self.fq_cls):
                    fq_union_set[node] = fq_union_set[prev_node]
                else:
                    fq_union_set[node] = node

        for k, v in fq_union_set.items():
            if k is not v:
                k.replace_all_uses_with(v)

        gm.graph.lint()
        gm.graph.eliminate_dead_code()
        return GraphModule(gm, gm.graph)
