"""Build the platform-specific adaptive native library with the wheel."""
from pathlib import Path
import os
import platform
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).resolve().parent
ADAPTIVE = ROOT / "src" / "splatmesh" / "adaptive"
LIBRARY = {"Darwin": "libremi_adaptive.dylib", "Linux": "libremi_adaptive.so",
           "Windows": "remi_adaptive.dll"}.get(platform.system(), "")


class BuildPy(build_py):
    def run(self):
        target = ADAPTIVE / "_native" / LIBRARY
        if not LIBRARY:
            raise SystemExit("Unsupported platform for the adaptive mesher")
        if not target.is_file():
            subprocess.run([sys.executable, str(ADAPTIVE / "build_native.py")], check=True)
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class PlatformWheel(bdist_wheel):
    """The library is loaded with ctypes, so it is a py3-none-<platform> wheel."""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, platform_tag = super().get_tag()
        target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if sys.platform == "darwin" and target:
            platform_tag = f"macosx_{target.replace('.', '_')}_{platform.machine()}"
        return "py3", "none", platform_tag


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": BuildPy, "bdist_wheel": PlatformWheel},
)
