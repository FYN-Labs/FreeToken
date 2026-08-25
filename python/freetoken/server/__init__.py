"""Server package exports without importing the CUDA runtime eagerly."""

from __future__ import annotations


def __getattr__(name: str):
    if name == "launch_server":
        from .launch import launch_server

        return launch_server
    raise AttributeError(name)


__all__ = ["launch_server"]
