import inspect
import time
import traceback
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar, cast

def timer(func):
    """Decorator to time the execution of a function."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        print(f"Starting {func.__name__} at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Finished {func.__name__} at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        print(f"Execution {func.__name__} time: {end_time - start_time:.4f} seconds")
        return result

    return wrapper

def safe_run(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            print(f"Error in {func.__name__}: {e}")
            # Print full traceback to help locate the exact failure point
            traceback.print_exc()
            # Re-raise so the caller (and VS Code Problems panel) can show the stack trace
            raise
    return wrapper