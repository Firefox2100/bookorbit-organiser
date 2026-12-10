"""BookOrbit Organiser."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bookorbit-organiser")
except PackageNotFoundError:  # Running directly from an unpacked source tree.
    __version__ = "0+unknown"

