class QconfigMapping:
    def __init__(self) -> None:
        self._global_qconfig = None
        self._name2qconfig = {}
        self._module2qconfig = {}

    def set_global(self, qconfig):
        self._global_qconfig = qconfig

    def set_name(self, name: str, qconfig):
        self._name2qconfig[name] = qconfig

    def set_module(self, module_cls, qconfig):
        self._module2qconfig[module_cls] = qconfig

    def query_qconfig(self, name=None, module=None, node=None):
        if qconfig := self._name2qconfig.get(name):
            return qconfig

        if qconfig := self._module2qconfig.get(type(module)):
            return qconfig

        return self._global_qconfig
