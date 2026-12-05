import inspect
from itertools import zip_longest

text_type = str
string_type = str


def with_str_method(cls):
    return cls


def with_repr_method(cls):
    return cls


def get_methods(cls):
    yield from inspect.getmembers(cls, predicate=inspect.isfunction)


__all__ = [
    "get_methods",
    "string_type",
    "text_type",
    "with_repr_method",
    "with_str_method",
    "zip_longest",
]
