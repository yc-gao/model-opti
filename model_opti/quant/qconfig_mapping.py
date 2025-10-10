import torch.nn as nn


class QconfigMapping:
    def __init__(self) -> None:
        self._global_qconfig = None
        self._name_qconfig_mapping = {}
        self._module_qconfig_mapping = {}

    def set_global(self, qconfig):
        self._global_qconfig = qconfig

    def set_name(self, name: str, qconfig):
        self._name_qconfig_mapping[name] = qconfig

    def set_module(self, module_cls: nn.Module, qconfig):
        self._module_qconfig_mapping[module_cls] = qconfig

    def query_qconfig(self, name=None, module=None, node=None):
        if qconfig := self._name_qconfig_mapping.get(name):
            return qconfig

        if qconfig := self._module_qconfig_mapping.get(type(module)):
            return qconfig

        return self._global_qconfig
