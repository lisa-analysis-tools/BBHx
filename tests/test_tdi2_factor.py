# The TDI 2 factor of the frequency-domain response (issue #24)

# Copyright (C) 2026 Michael L. Katz
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import unittest

import numpy as np
from lisatools.detector import EqualArmlengthOrbits

from bbhx.response.fastfdresponse import LISATDIResponse
from bbhx.utils.constants import C_SI, PC_SI, YRSID_SI
from bbhx.waveforms.phenomhm import PhenomHMAmpPhase

try:
    import cupy as xp

    force_backend = "gpu"
except (ImportError, ModuleNotFoundError):
    xp, force_backend = np, "cpu"


class TDI2FactorTest(unittest.TestCase):
    def test_every_channel_set(self):
        # with equal arms, TDI 2 is TDI 1 times the same factor in every channel
        wave = PhenomHMAmpPhase(force_backend=force_backend, run_phenomd=False)
        wave(1e6, 5e5, 0.2, 0.4, 18e9 * PC_SI, 0.0, 0.0, 0.8 * YRSID_SI, 1024)
        orbits = EqualArmlengthOrbits(force_backend=force_backend)
        orbits.configure(linear_interp_setup=True)
        x = np.pi * wave.freqs_shaped * orbits.armlength / C_SI
        factor = -2.0j * xp.sin(4.0 * x) * xp.exp(4.0j * x)

        def transfer(tag, tdi2):
            response = LISATDIResponse(
                TDItag=tag, tdi2=tdi2, orbits=orbits, force_backend=force_backend
            )
            response(
                wave.freqs.copy(), np.pi / 4, np.pi / 6, np.pi / 5, np.pi / 7, 0.0,
                wave.freqs_shaped.shape[-1], phase=wave.phase.copy(), tf=wave.tf.copy(),
                modes=wave.modes,
            )
            return xp.asarray(
                [response.transferL1, response.transferL2, response.transferL3]
            )

        for tag in ("AET", "XYZ"):
            with self.subTest(tag):
                want = factor * transfer(tag, False)
                error = xp.abs(transfer(tag, True) - want).max() / xp.abs(want).max()
                self.assertLess(float(error), 1e-10)


if __name__ == "__main__":
    unittest.main()
