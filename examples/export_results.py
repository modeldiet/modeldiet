"""Export a profile to JSON and Markdown, then load the JSON."""

from pathlib import Path

from modeldiet import ProfileResult, profile_callable


def calculate(n: int) -> int:
    """Return the sum of the first n squared integers."""
    return sum(i**2 for i in range(n))


if __name__ == "__main__":
    result = profile_callable(calculate, kwargs={"n": 10_000})
    json_path = Path("profile.json")
    result.to_json(json_path)
    result.to_markdown("profile.md")
    ProfileResult.from_json(json_path).summary()
