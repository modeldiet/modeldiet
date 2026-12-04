"""Report profiling data during a normal function call."""

from modeldiet import profile_function


@profile_function
def calculate(n: int) -> int:
    """Return the sum of the first n squared integers."""
    return sum(i**2 for i in range(n))


if __name__ == "__main__":
    print(f"Returned value: {calculate(10_000)}")
