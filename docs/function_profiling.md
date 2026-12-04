# Function profiling

Use `profile_callable` when you want a result object. It binds arguments in
the same way as a normal Python call and times one invocation by default.

```python
from modeldiet import profile_callable


def calculate(n, *, offset=0):
    return offset + sum(i**2 for i in range(n))


result = profile_callable(calculate, args=(10_000,), kwargs={"offset": 5})
result.summary()
```

Use `@profile_function` to keep ordinary calling syntax and print a profile
each time. It runs the function once, returns its original value, and
propagates its exception. The timing includes memory instrumentation overhead.
If memory instrumentation fails, the function still runs only once and a
successful call keeps its return value.

```python
from modeldiet import profile_function


@profile_function
def calculate_and_report(n):
    return sum(i**2 for i in range(n))


value = calculate_and_report(10_000)
```

Explicitly allow additional calls only when the workload can safely repeat.

```python
result = profile_callable(
    calculate,
    args=(10_000,),
    metrics=["latency", "memory"],
    warmup=2,
    repetitions=5,
    allow_repeat=True,
)
```

For separate latency and memory passes, pass the **undecorated** callable as
in the first example. If a function already has this decorator, use
`calculate_and_report.__wrapped__` to time the underlying function. The combined example
runs two latency warmups, five timed calls, and one memory call. A memory-only
selection runs once. To time a generator, coroutine, or other lazy workload,
supply a synchronous function that drives it to completion.
