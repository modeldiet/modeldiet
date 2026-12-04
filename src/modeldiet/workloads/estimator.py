"""Represent calls to a fitted estimator without importing an ML library."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from typing import Any

from modeldiet.workloads.base import BaseWorkload


class EstimatorWorkload(BaseWorkload):
    """Bind a fitted estimator and representative tabular inputs.

    Parameters
    ----------
    estimator : object
        Fitted object providing a callable `predict(X)`.
    X : table
        A 2D array, DataFrame or rectangular sequence of rows.
    batch_size : int, default=1
        Maximum rows in each measured call. The last batch may be smaller.
    """

    def __init__(self, estimator: Any, X: Any, batch_size: int = 1) -> None:
        predict = getattr(estimator, "predict", None)
        if not callable(predict):
            raise TypeError("model must provide a callable predict(X) method")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        shape = getattr(X, "shape", None)
        if shape is not None:
            if len(shape) != 2:
                raise ValueError("X must be 2D with shape (n_samples, n_features)")
            sample_count, feature_count = shape
        elif isinstance(X, Sequence) and not isinstance(X, (str, bytes, bytearray)):
            sample_count = len(X)
            feature_count = len(X[0]) if sample_count and self._is_row(X[0]) else 0
            for row in X:
                if not self._is_row(row) or len(row) != feature_count:
                    raise ValueError("X must contain rectangular rows")
        elif X is None:
            raise ValueError("X must contain representative tabular data")
        else:
            raise TypeError("X must be a 2D array, DataFrame, or sequence of rows")

        if sample_count < 1 or feature_count < 1:
            raise ValueError("X must contain at least one sample and one feature")

        self.predict = predict
        self.X = X
        self.name = type(estimator).__name__
        self.model_module = type(estimator).__module__
        self.sample_count = int(sample_count)
        self.feature_count = int(feature_count)
        self.batch_size = batch_size

    @staticmethod
    def _is_row(row: Any) -> bool:
        if isinstance(row, (str, bytes, bytearray, Mapping)):
            return False
        shape = getattr(row, "shape", None)
        return len(shape) == 1 if shape is not None else isinstance(row, Sequence)

    def execute(self) -> Any:
        """Predict once on the entire original input table."""
        return self.predict(self.X)

    def calls(self) -> Iterator[Callable[[], Any]]:
        """Yield a pass of prediction calls with type-preserving row slices."""
        if self.batch_size > 1 and self.batch_size >= self.sample_count:
            yield self.execute
            return
        rows = getattr(self.X, "iloc", self.X)
        for start in range(0, self.sample_count, self.batch_size):
            yield partial(self.predict, rows[start : start + self.batch_size])
