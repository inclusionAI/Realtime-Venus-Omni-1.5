"""Timeout compatibility for the Python 3.10 Omni serving image and newer hosts."""
import asyncio

try:
    from asyncio import timeout
except ImportError:  # Python 3.10
    from async_timeout import timeout

# In Python 3.10, wait_for and ordinary blocking adapters use different exceptions.
TIMEOUT_ERRORS = (TimeoutError, asyncio.TimeoutError)

__all__ = ["TIMEOUT_ERRORS", "timeout"]
