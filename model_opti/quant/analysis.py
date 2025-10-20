import itertools

import torch.nn as nn

from .fake_quantize import FakeQuantize


class _FakeQuantizeGroup:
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
    fqs = _FakeQuantizeGroup([
        m for m in module.modules()
        if isinstance(m, FakeQuantize) and m.fake_quant_enabled and m.observer_enabled
    ])
    fq_groups = {
        k: _FakeQuantizeGroup(tuple(v))
        for k, v in itertools.groupby(fqs.fqs(), lambda fq: fq.leading_op)
    }

    fqs.disable()
    for key, group in fq_groups.items():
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
