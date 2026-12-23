# Running checks in parallel

`fv_sweep.py` starts plain Python processes that import your file by path. That avoids most of the problems
below: no `__main__` guard, nothing pickled, the same behaviour on every OS. This page is for tuning it, and for
code that uses `multiprocessing` or `concurrent.futures` directly.

## How many workers

- Memory is usually the limit. The summary prints peak memory per worker; keep workers x peak well under free RAM.
  Swapping is slower than running serially, and the OS may kill workers, which shows up as `crash`.
- The default is half the logical CPUs, at most 8. For CPU-bound work, going past physical cores gains little.
- Laptops slow down when hot, so measure instead of assuming linear scaling.
- If the check waits on network or disk, more workers than cores is fine, but respect rate limits.

## Thread oversubscription

NumPy's BLAS, numba, and polars each start a thread per core. Eight workers with 16 threads each is 128 threads
fighting over 16 cores, often slower than one worker. The runner sets the thread variables to 1 per worker. Raise
`--threads` when one large matrix operation dominates and lower `--workers` to match. In your own code, set
`OMP_NUM_THREADS` and similar before importing numpy; later has no effect.

## Sharing price data

Returning `np.load("prices.npy", mmap_mode="r")` from `--setup` lets all workers share one copy through the OS page
cache, on every platform, with no cleanup. `multiprocessing.shared_memory` also works but must be unlinked, and on
Windows it disappears when the last handle closes. Passing DataFrames as task arguments copies them each time.

## multiprocessing directly

- Windows and macOS **spawn**: each child imports the main script again. Without `if __name__ == "__main__":` it
  fails with a bootstrapping error or starts processes recursively. Code from `python -c`, stdin or a notebook cannot be
  re-imported, so put the function in a file.
- Python 3.14 changed the default on Linux from `fork` to `forkserver`. Scripts that relied on inheriting globals from
  the parent break there. Load data in an initializer, or request a context explicitly.
- Lambdas, closures, open files and database connections cannot be pickled.
- `Future.result(timeout=...)` stops waiting but does not stop the work. Killing a hung task means killing its process.
- If one worker dies, `ProcessPoolExecutor` raises `BrokenProcessPool` and every unfinished task is lost.
- Very short tasks cost more to send than to run. Pass `chunksize`, or give each task several parameter sets.

## Threads, free-threading, interpreters

Threads speed up Python code only when the GIL is released: I/O, many large numpy operations, numba with `nogil=True`.
The free-threaded build (`python3.14t`) is officially supported from 3.14 and lets threads run Python in parallel, but
it is a separate install, single-threaded code is somewhat slower, and importing an extension that does not
declare support turns the GIL back on. Check `sys._is_gil_enabled()` after your imports. 3.14 also adds
`InterpreterPoolExecutor`; many C extensions do not support it yet. For checks, separate processes remain the
safe default, because a crash or hang stays contained.

## Order and randomness

Results are written in grid order whatever order they finish in. In your own code, do not depend on completion
order, and derive each task's seed from its parameters rather than its worker. Otherwise changing the worker count
changes the answer.
