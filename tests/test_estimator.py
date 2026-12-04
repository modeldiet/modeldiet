"""Check input validation and prediction call grouping."""

import pytest

from modeldiet.workloads import EstimatorWorkload


class Estimator:
    def predict(self, X):
        return X


@pytest.fixture
def estimator():
    return Estimator()


class TestEstimatorWorkload:
    @pytest.mark.parametrize("X", [[[1, 2], [3, 4]], ((1, 2), (3, 4))])
    def test_preserves_lists_and_tuples(self, estimator, X):
        workload = EstimatorWorkload(estimator, X)
        assert workload.execute() is X
        calls = [call() for call in workload.calls()]
        assert calls == [X[:1], X[1:]]
        assert all(type(call) is type(X) for call in calls)

    def test_batch_includes_partial_final_batch(self, estimator):
        X = [[1], [2], [3]]
        assert [call() for call in EstimatorWorkload(estimator, X, 2).calls()] == [
            [[1], [2]],
            [[3]],
        ]
        first_call = next(EstimatorWorkload(estimator, X, 3).calls())
        assert first_call() is X

    def test_numpy_slices_keep_shape_and_type(self, estimator):
        np = pytest.importorskip("numpy")
        X = np.arange(6).reshape(3, 2)
        workload = EstimatorWorkload(estimator, X)
        calls = [call() for call in workload.calls()]
        assert all(
            isinstance(call, np.ndarray) and call.shape == (1, 2) for call in calls
        )
        assert np.array_equal(calls[1], X[1:2])
        with pytest.raises(ValueError, match="2D"):
            EstimatorWorkload(estimator, X[0])
        assert EstimatorWorkload(estimator, [X[0], X[1]]).feature_count == 2

    def test_dataframe_slices_keep_columns_and_index(self, estimator):
        pd = pytest.importorskip("pandas")
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=[70, 100])
        first, second = [call() for call in EstimatorWorkload(estimator, X).calls()]
        pd.testing.assert_frame_equal(first, X.iloc[:1])
        pd.testing.assert_frame_equal(second, X.iloc[1:])

    def test_invalid_estimator(self):
        with pytest.raises(TypeError, match="predict"):
            EstimatorWorkload(object(), [[1]])

    @pytest.mark.parametrize(
        "X", [None, [], [1, 2], [[], []], [[1], [2, 3]], [{"a": 1}]]
    )
    def test_invalid_input_shape(self, estimator, X):
        with pytest.raises(ValueError, match="X must"):
            EstimatorWorkload(estimator, X)

    def test_invalid_input_type(self, estimator):
        with pytest.raises(TypeError, match="array"):
            EstimatorWorkload(estimator, "text")

    @pytest.mark.parametrize("size", [0, True, 1.5])
    def test_invalid_batch_size(self, estimator, size):
        with pytest.raises(ValueError, match="batch_size"):
            EstimatorWorkload(estimator, [[1]], size)
