"""A lisatools with other C++ headers than those of the build is refused."""

import unittest
from types import SimpleNamespace

from bbhx.cutils import _check_header_version
from gpubackendtools.gpubackendtools import BackendUnavailableException


def module(number):
    return SimpleNamespace(LISATOOLS_HEADER_ABI_VERSION=number)


class HeaderVersionTest(unittest.TestCase):
    def test_the_compiled_module_has_the_number(self):
        import bbhx_backend_cpu.cbbhx as compiled

        self.assertGreaterEqual(compiled.LISATOOLS_HEADER_ABI_VERSION, 1)

    def test_another_number_is_refused(self):
        with self.assertLogs("bbhx.cutils", "WARNING"), self.assertRaisesRegex(BackendUnavailableException, "version 1 .* has version 2"):
            _check_header_version(module(1), module(2))

    def test_the_same_number_or_none(self):
        _check_header_version(module(3), module(3))
        _check_header_version(module(3), SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
