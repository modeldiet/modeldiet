# Command-line interface

Install the local package to make the `modeldiet` command available. Pass only
trusted local Python scripts. Importing the specified file runs its
module-level code, just as a normal Python import would. Keep example or
demo entry points under `if __name__ == "__main__":` to control what runs
on import.

```bash
modeldiet profile function examples/profile_function.py calculate --args '[10000]'
modeldiet profile function examples/profile_function.py calculate --kwargs '{"n": 10000}' --export results.json
modeldiet profile model examples/profile_logistic_regression.py create_workload --export model.json
```

The function name must refer to a top-level callable. Pass a JSON array to
`--args` and a JSON object to `--kwargs`. The model command calls a zero-argument
factory once. The factory returns a tuple `(fitted_estimator, X)`. It may fit
the estimator itself. The profiler measures only after the factory returns.

Both commands accept `--metrics`, `--warmup`, `--repetitions`,
`--include-environment` and `--export`. The model command accepts
`--batch-size`. The function command needs `--allow-repeat` if the selection
involves more than one call. Use `--help` on each command for its options.

A successful profile exits with status 0. A script, argument-content,
measurement or export error prints a message to stderr and exits with status 1.
Argument syntax errors reported by argparse exit with status 2.
