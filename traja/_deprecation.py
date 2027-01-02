"""Warnings for the neural network code, which will be removed in traja 28.0."""

import functools
import inspect
import sys
import warnings


def _called_from_traja() -> bool:
    """Whether traja itself, and not the user, called the deprecated object."""
    name = sys._getframe(2).f_globals.get("__name__", "")
    return name.startswith("traja.") and not name.startswith("traja.tests.")


def deprecated(obj):
    """Decorate a class or function so that using it shows a warning.

    It is a ``FutureWarning`` because Python hides a ``DeprecationWarning`` in most cases.
    """
    # A class with its own __new__ may call __init__ itself, so warn in __new__
    name = "__new__" if "__new__" in vars(obj) else "__init__"
    func = getattr(obj, name) if inspect.isclass(obj) else obj
    message = (
        f"{obj.__name__} is deprecated and will be removed in traja 28.0. "
        "To keep using it, install 'traja<28'."
    )

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not _called_from_traja():
            warnings.warn(message, FutureWarning, stacklevel=2)
        return func(*args, **kwargs)

    if inspect.isclass(obj):
        setattr(obj, name, wrapper)
        return obj
    return wrapper
