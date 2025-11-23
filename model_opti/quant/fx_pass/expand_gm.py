from torch.fx import GraphModule


class GraphModuleExpander:
    def expand_gm(self, gm, node):
        sub_gm = self.transform(gm.get_submodule(node.target))
        placeholder_nodes = [
            node for node in sub_gm.graph.nodes if node.op == 'placeholder']
        value_remap = {k: v for k, v in zip(placeholder_nodes, node.args)}
        with gm.graph.inserting_before(node):
            for sub_node in sub_gm.graph.nodes:
                if sub_node.op == 'placeholder':
                    continue
                if sub_node.op == 'output':
                    arg_nodes = tuple(value_remap[arg]
                                      for arg in sub_node.args)
                    if len(arg_nodes) > 1:
                        new_node = gm.graph.call_function(
                            tuple, arg_nodes)
                    else:
                        new_node = arg_nodes[0]
                    node.replace_all_uses_with(new_node)
                    continue

                new_node = gm.graph.node_copy(
                    sub_node,
                    lambda n: value_remap[n])
                value_remap[sub_node] = new_node
                if new_node.op in ('get_attr', 'call_module', 'call_method'):
                    new_node.target = f'{node.target}.{new_node.target}'

    def transform(self, gm):
        for node in gm.graph.nodes:
            if node.op == 'call_module' and isinstance(gm.get_submodule(node.target), GraphModule):
                self.expand_gm(gm, node)

        gm.graph.lint()
        gm.graph.eliminate_dead_code()
        gm.recompile()
        return gm
