from contextlib import contextmanager

import torch
import torch.nn.functional as F


class MetricBase:
    class Session:
        def __init__(self, name, payload, diff_func) -> None:
            self.name = name
            self.payload = payload
            self._diff_func = diff_func

            self._metrics = []

        def update(self, y_orig, y_fq):
            metrics = [
                [
                    self._diff_func(torch.flatten(
                        y0), torch.flatten(y1)).item()
                ]
                for y0, y1 in zip(y_orig, y_fq)
            ]
            if not self._metrics:
                self._metrics = metrics
                metrics = []

            for old_metric, new_metric in zip(self._metrics, metrics):
                old_metric.extend(new_metric)

        def metrics(self, reduction=None):
            reduction_func = {
                'max': max,
                'min': min,
                'sum': sum,
                'mean': lambda x: sum(x) / len(x),
            }
            return [
                reduction_func[reduction](m) if reduction else m
                for m in self._metrics
            ]

    def __init__(self, diff_func) -> None:
        self._diff_func = diff_func

        self._sessions = []

    def sessions(self):
        for sess in self._sessions:
            yield sess

    def commit_session(self, sess):
        self._sessions.append(sess)

    @contextmanager
    def new_session(self, name=None, payload=None):
        sess = self.Session(name, payload, self._diff_func)
        try:
            yield sess
        finally:
            self.commit_session(sess)


class CosineSimilarity(MetricBase):
    def __init__(self) -> None:
        super().__init__(lambda y0, y1: F.cosine_similarity(y0, y1, dim=0))

class MSE(MetricBase):
    def __init__(self) -> None:
        super().__init__(F.mse_loss)

