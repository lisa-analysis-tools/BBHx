# Making a release

A release is a git tag. Pushing the tag `vX.Y.Z` builds all files, tests them, and waits for the
owner's approval before anything reaches PyPI. The workflow is `.github/workflows/publish.yml`.

No file holds the version: it is read from the tag. Beta versions look like `v2.0.0b1`, without a
hyphen. A tag that differs from the package version stops the workflow at once. Tags that are not
releases must not contain a digit: the version is counted from the nearest tag that has one.

| Project on PyPI | Files |
|---|---|
| `bbhx` | wheels for Python 3.12 to 3.14 on Linux x86-64, Linux arm64 and macOS arm64 (15 or later); the source distribution |
| `bbhx-cuda12x`, `bbhx-cuda13x` | wheels for Python 3.12 to 3.14 on Linux x86-64; each requires exactly the same version of `bbhx`, CuPy, and the matching plug-ins of `lisaanalysistools` and `gpubackendtools` |

BBHx is licensed under the GPL, version 3 or later. The licence file is in every file of a release, and
`tools/check_wheels.py` stops a release without it.

## Order

GPUBackendTools, Eryn, lisa-analysis-tools, then BBHx and GBGPU, then the LATW tutorials. A release
of this package is built with `gpubackendtools` and `lisaanalysistools` from PyPI and stops at once if
PyPI lacks the versions that `pyproject.toml` asks for.

`install.sh` of lisa-analysis-tools and the tests on GitHub build the packages from their branches, and
count the versions from the last tag there. So merge these requirements into `dev` only when `dev` of
lisa-analysis-tools has the tag `v2.0.0b1`. Otherwise `install.sh` stops with "No matching distribution
found for lisaanalysistools>=2.0.0b1".

## Before the release

- `dev` is merged into `master` by pull request, and the tests pass there.
- The requirements in `pyproject.toml` name the versions of the other packages that are released with
  this one. `nanobind` has the same exact version in all compiled packages: they share compiled types.

## Steps

1. **Try the build.** On GitHub: Actions, "Build and publish wheels", "Run workflow", on the branch
   to be released. This never publishes, and its files carry a version ending in `.post1.dev<run>`.
2. **Test on a GPU,** which GitHub's machines do not have. Download `dist-cpu-Linux-x86_64` and the
   CUDA files from the run, install the two wheels that fit, and run in a checkout:
   `python tools/smoke_cuda.py cuda12x` and `python -m unittest discover -s tests -t .`
3. **Push the tag** from an up-to-date `master`:
   `git tag -a v2.0.0b1 -m "bbhx 2.0.0b1"`, then `git push origin v2.0.0b1`.
4. **Approve.** When the job "All files of a release" is green, the job "Publish on PyPI" waits in
   the run: "Review deployments", `pypiconf`. **A version on PyPI can be withdrawn, never replaced.**
5. **Check** in a new environment: `pip install bbhx==2.0.0b1`, then
   `python tools/smoke_cpu.py`. uv up to 0.11 finds the beta versions of the other packages only if
   you name them: `uv pip install bbhx==2.0.0b1 "lisaanalysistools>=2.0.0b1" "eryn>=1.3.0b1"
   "gpubackendtools>=0.2.0b1"`. Not `--prerelease allow`: that also takes the release candidates of
   SciPy and all others.
6. **Write the release page:** `gh release create v2.0.0b1 --verify-tag --prerelease --generate-notes`.
   This also publishes the documentation, after an approval of its own.
7. Merge `master` back into `dev`, so that versions there count from the new tag.

## Setup at PyPI, once

Publishing uses PyPI's trusted publishing: PyPI knows this workflow, and there is no password. Until
that is set up, the last job fails with "Trusted publishing exchange failure" and uploads nothing.
The four values are the same for all three projects:

> owner `lisa-analysis-tools`, repository `BBHx`, workflow `publish.yml`, environment `pypiconf`

1. `bbhx` and `bbhx-cuda12x` exist: on the page of each choose Manage,
   Publishing, and add a GitHub publisher.
2. `bbhx-cuda13x` does not exist yet: in the account settings choose Publishing, and add
   a *pending* publisher with this project name. PyPI creates the project at the first upload.

After the first release delete `TWINE_PASSWORD`, `TWINE_USERNAME` and `TWINE_REPOSITORY` from the
environment `pypiconf` on GitHub, and the token at PyPI. The environment must keep its required
reviewer. It should allow tags `v*.*.*` only.

## When a job fails

If it is any job but the last, nothing has been published. Correct the cause, delete the tag
(`git push --delete origin v2.0.0b1`, `git tag -d v2.0.0b1`) and push it again on the new commit. Once
a file has reached PyPI, keep the tag: repeat the last job, which skips the files that are there, or
use the next version if the code has to change.
