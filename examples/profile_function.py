"""Profile one call to an ordinary Python function."""

from modeldiet import profile_callable


def calculate(n: int) -> int:
    """Return the sum of the first n squared integers."""
    return sum(i**2 for i in range(n))


if __name__ == "__main__":
    profile_callable(calculate, args=(10_000,)).summary()
