"""Run logistic regression profiling after fitting the estimator."""

from modeldiet import profile_model


def create_workload():
    """Return a fitted logistic regression model and representative rows."""
    from sklearn.linear_model import LogisticRegression

    X_train = [[0, 1], [0, 2], [1, 1], [3, 2], [4, 3], [4, 4]]
    y_train = [0, 0, 0, 1, 1, 1]
    X_profile = [[1, 2], [3, 3], [4, 2]]
    estimator = LogisticRegression().fit(X_train, y_train)
    return estimator, X_profile


if __name__ == "__main__":
    model, X = create_workload()
    profile_model(model, X, metrics=["latency", "memory"]).summary()
