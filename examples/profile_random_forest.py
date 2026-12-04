"""Run batch prediction profiling for a fitted random forest."""

from modeldiet import profile_model


def create_workload():
    """Return a fitted random forest model and representative rows."""
    from sklearn.ensemble import RandomForestClassifier

    X_train = [[0, 1], [0, 2], [1, 1], [3, 2], [4, 3], [4, 4]]
    y_train = [0, 0, 0, 1, 1, 1]
    X_profile = [[1, 2], [3, 3], [4, 2]]
    estimator = RandomForestClassifier(n_estimators=8, random_state=7)
    return estimator.fit(X_train, y_train), X_profile


if __name__ == "__main__":
    model, X = create_workload()
    profile_model(model, X, batch_size=2, repetitions=3).summary()
