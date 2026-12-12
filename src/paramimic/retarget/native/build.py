"""Build the native PA kernel against the active MuJoCo package and Eigen headers."""

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco


def eigen_headers(configured):
    if configured is not None:
        candidates = (Path(configured).expanduser(),)
    else:
        candidates = (
            Path(sys.prefix) / "include/eigen3",
            Path("/usr/include/eigen3"),
            Path("/usr/local/include/eigen3"),
            Path("/opt/homebrew/include/eigen3"),
        )
    for directory in candidates:
        if (directory / "Eigen/Sparse").is_file():
            return directory
    raise FileNotFoundError("Install Eigen headers or set EIGEN_INCLUDE_DIR")


def load_library(settings):
    """Reuse a local build until the source or active MuJoCo library changes."""
    source = Path(__file__).with_name("geometry.cpp")
    package = Path(mujoco.__file__).resolve().parent
    darwin = sys.platform == "darwin"
    if not darwin and not sys.platform.startswith("linux"):
        raise ValueError("Native PA is supported on Linux and macOS; use pa=lbfgsb")
    library_pattern = "libmujoco*.dylib" if darwin else "libmujoco.so*"
    mujoco_library = next(iter(sorted(package.glob(library_pattern))), None)
    if mujoco_library is None:
        raise FileNotFoundError(f"No MuJoCo shared library in {package}")

    directory = Path(settings.build_directory).expanduser().resolve()
    suffix = ".dylib" if darwin else ".so"
    output = (
        directory
        / f"geometry-{sys.platform}-{platform.machine()}-{mujoco.__version__}{suffix}"
    )
    newest_input = max(source.stat().st_mtime_ns, mujoco_library.stat().st_mtime_ns)
    if not output.exists() or output.stat().st_mtime_ns < newest_input:
        headers = eigen_headers(settings.eigen_include)
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temporary:
            compiled = Path(temporary) / output.name
            command = [
                settings.cxx,
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                "-ffp-contract=off",
                "-fPIC",
                "-dynamiclib" if darwin else "-shared",
                "-I",
                str(headers),
                "-I",
                str(package / "include"),
                str(source),
                str(mujoco_library),
                f"-Wl,-rpath,{package}",
                "-o",
                str(compiled),
            ]
            subprocess.run(command, check=True)
            os.replace(compiled, output)
    return ctypes.CDLL(str(output))
