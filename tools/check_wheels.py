"""Check built wheels and the source distribution without installing them.

    python tools/check_wheels.py DIRECTORY                      each file by itself
    python tools/check_wheels.py DIRECTORY --release VERSION    and that a release is complete

For each file: it holds what it must and nothing else, and it is not too large for PyPI. It
carries the licence, and a wheel also those of the libraries of other projects that are linked
into its module. None of its requirements is one that PyPI refuses. There is no data
in it. A plug-in requires the matching versions of the other packages. A Linux module needs
only the libraries that are expected, and the CPU code for x86-64 has no AVX instructions,
since the wheels have to run on every processor of the baseline x86-64-v2 (BBHX_MARCH=portable
in CMakeLists.txt).

Uses the standard library, and readelf and objdump for Linux wheels.
"""

import argparse
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import Parser

PYTHONS = ("cp312", "cp313", "cp314")
CPU_PLATFORMS = (
    r"manylinux_\d+_\d+_x86_64",
    r"manylinux_\d+_\d+_aarch64",
    r"macosx_\d+_\d+_arm64",
)
CUDA_PLATFORMS = (r"manylinux_\d+_\d+_x86_64",)
CUDA_FLAVORS = ("cuda12x", "cuda13x")

SIZE_LIMIT = 100 * 1024**2  # PyPI refuses larger files

SOURCE = re.compile(r"\.(py|cu|cxx|hh|hpp|h|cmake|in|typed)$|(^|/)CMakeLists\.txt$")

LICENCE = "GNU GENERAL PUBLIC LICENSE"
CLASSIFIER = "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)"

SDIST_TOP = {
    "CHANGELOG.md", "CLAUDE.md", "CMakeLists.txt", "CONTRIBUTING.md", "CONTRIBUTORS.md", "LICENSE",
    "PKG-INFO", "README.md", "RELEASING.md", "cmake", "pyproject.toml", "src", "tests", "tools",
}  # fmt: skip

# Libraries of other projects that are linked into the module, by their names in
# LICENSES_bundled.txt and by a name that is in their code
STATIC = {"LAPACK": b"LAPACKE_", "nanobind": b"nanobind", "robin-map": b"nanobind"}

SYSTEM_LIBRARIES = re.compile(
    r"(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|ld-linux.*)\.so\.\d+$"
)
# cuSPARSE has the major version 12 in CUDA 12 and in CUDA 13
CUDA_LIBRARIES = {
    "cuda12x": {"libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"}
    | {"libnvJitLink.so.12", "libcusparse.so.12"},
    "cuda13x": {"libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"}
    | {"libnvJitLink.so.13", "libcusparse.so.12"},
}
# A line of objdump: address, bytes, instruction. All AVX instructions begin with "v".
AVX = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2} )+\s*(?:\{\w+\} )?(v[a-z0-9]+)", re.MULTILINE)
NOT_AVX = {"verr", "verw", "vmcall", "vmlaunch", "vmresume", "vmxoff"}


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def check_wheel(path):
    """Return the list of what is wrong with one wheel."""
    problems = []
    name, version, _, _, platforms = path.name.removesuffix(".whl").split("-")
    flavor = name.removeprefix("bbhx").lstrip("_")  # "" for the core package
    backend = f"bbhx_backend_{flavor or 'cpu'}"
    info = f"{name}-{version}.dist-info"

    with zipfile.ZipFile(path) as wheel, tempfile.TemporaryDirectory() as directory:
        files = {f for f in wheel.namelist() if not f.endswith("/")}

        modules = {f for f in files if re.match(rf"{backend}/cbbhx\.cpython-.*\.so$", f)}
        if len(modules) != 1:
            problems.append(f"expected one compiled module in {backend}/, found {modules or 0}")

        allowed = {backend, info}
        if not flavor:
            allowed.add("bbhx")
        others = sorted({f.split("/")[0] for f in files} - allowed)
        if others:
            problems.append(f"unexpected in the top directory: {others}")
        rest = {f for f in files - modules if not f.startswith(info) and not SOURCE.search(f)}
        if rest:
            problems.append(f"not code: {sorted(rest)}")
        problems += check_licences(wheel, files, modules, info)

        metadata = wheel.read(f"{info}/METADATA").decode()
        parsed = Parser().parsestr(metadata)
        requires = parsed.get_all("Requires-Dist", [])
        if any("://" in r for r in requires):
            problems.append("PyPI refuses requirements with a web address")
        licences = [f for f in files if re.fullmatch(rf"{re.escape(info)}/licenses/LICENSE", f)]
        if not licences or LICENCE not in wheel.read(licences[0]).decode():
            problems.append("the licence file is missing")
        if CLASSIFIER not in parsed.get_all("Classifier", []):
            problems.append(f"the metadata lack '{CLASSIFIER}'")
        if flavor:
            for needed in (
                f"bbhx=={version}",
                f"cupy-{flavor}",
                f"gpubackendtools-{flavor}",
                f"lisaanalysistools-{flavor}",
            ):
                if not any(r.startswith(needed) for r in requires):
                    problems.append(f"does not require {needed}")
        elif any("cupy" in r for r in requires):
            problems.append("the core package must not require CuPy")

        if "linux" in platforms:
            for module in modules:
                file = wheel.extract(module, directory)
                problems += check_linux_module(file, flavor, platforms)
    return problems


def check_licences(wheel, files, modules, info):
    """Every library of another project needs its licence in the wheel."""
    texts = [wheel.read(f).decode() for f in files if f == f"{info}/licenses/LICENSES_bundled.txt"]
    licensed = set(re.findall(r"^Name: (.+)$", "\n".join(texts), re.MULTILINE))
    held = {name for name, mark in STATIC.items() for m in modules if mark in wheel.read(m)}
    held |= {f for f in files if re.search(r"\.(dy)?libs/", f)}  # from auditwheel or delocate
    return [f"holds {name}, but not its licence" for name in sorted(held - licensed)]


def check_linux_module(file, flavor, platforms):
    """Libraries that a module needs, and the instructions that it uses."""
    problems = []
    needed = set(re.findall(r"\(NEEDED\).*\[(.*)\]", run("readelf", "-dW", file)))
    needed = {lib for lib in needed if not SYSTEM_LIBRARIES.match(lib)}
    unexpected = needed - CUDA_LIBRARIES.get(flavor, set())
    if unexpected:
        problems.append(f"needs unexpected libraries: {sorted(unexpected)}")

    if not flavor and "x86_64" in platforms:
        code = run("objdump", "-d", file)
        found = set(AVX.findall(code)) - NOT_AVX
        if found:
            problems.append(f"contains AVX instructions: {sorted(found)[:10]}")
        elif "ret" not in code:
            problems.append("objdump showed no code, so its instructions are not checked")
    return problems


def check_sdist(path):
    """Return the list of what is wrong with a source distribution."""
    with tarfile.open(path) as archive:
        files = {m.name.split("/", 1)[1] for m in archive.getmembers() if m.isfile()}
    problems = []
    others = sorted({f.split("/")[0] for f in files} - SDIST_TOP)
    if others:
        problems.append(f"unexpected in the top directory: {others}")
    if "LICENSE" not in files:
        problems.append("the licence file is missing")
    rest = sorted(f for f in files if f.startswith(("src/", "tests/")) and not SOURCE.search(f))
    if rest:
        problems.append(f"not code: {rest}")
    return problems


def check_release(directory, version):
    """Return the files that a release lacks, and those that do not belong to it."""
    expected = [("bbhx", p, s) for p in PYTHONS for s in CPU_PLATFORMS]
    expected += [
        (f"bbhx_{flavor}", p, s)
        for flavor in CUDA_FLAVORS
        for p in PYTHONS
        for s in CUDA_PLATFORMS
    ]
    remaining = sorted(f.name for f in directory.iterdir())
    problems = []
    for name, python, platform in expected:
        # A Linux wheel can carry several platform tags, joined by dots
        pattern = rf"{name}-{re.escape(version)}-{python}-{python}-{platform}(\.{platform})*\.whl"
        found = [f for f in remaining if re.fullmatch(pattern, f)]
        if len(found) == 1:
            remaining.remove(found[0])
        else:
            problems.append(f"expected one {name} {version} {python} {platform}, found {found}")
    sdist = f"bbhx-{version}.tar.gz"
    if sdist in remaining:
        remaining.remove(sdist)
    else:
        problems.append(f"{sdist} is missing")
    if remaining:
        problems.append(f"these files do not belong to the release: {remaining}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--release", metavar="VERSION")
    arguments = parser.parse_args()

    files = sorted(arguments.directory.glob("*.whl")) + sorted(arguments.directory.glob("*.tar.gz"))
    if not files:
        sys.exit(f"no wheels in {arguments.directory}")
    failed = False
    for file in files:
        problems = check_wheel(file) if file.suffix == ".whl" else check_sdist(file)
        size = file.stat().st_size
        if size > SIZE_LIMIT:
            problems.append("larger than the 100 MB that PyPI accepts")
        failed |= bool(problems)
        print(f"{'FAILED' if problems else 'ok':6}  {size / 1024**2:6.2f} MB  {file.name}")
        for problem in problems:
            print(f"        {problem}")
    if arguments.release:
        problems = check_release(arguments.directory, arguments.release)
        failed |= bool(problems)
        print("\n".join(problems) or f"release {arguments.release} is complete")
    sys.exit(failed)


if __name__ == "__main__":
    main()
