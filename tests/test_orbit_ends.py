"""The waveform leaves out 500 s at the start of the orbits. That has to cost next to nothing."""

import unittest

import numpy as np

from bbhx.waveforms.phenomhm import PhenomHMAmpPhase
from lisatools.sensitivity import get_sensitivity


class StartOfTheOrbitsTest(unittest.TestCase):
    def test_the_500_seconds_and_their_share_of_the_signal(self):
        gen = PhenomHMAmpPhase(force_backend="cpu", run_phenomd=False)
        merger = 10 * 86400.0
        for m1, m2 in ((1e6, 5e5), (1e5, 5e4)):
            with self.subTest(m1=m1):
                binary = [np.array([x]) for x in (m1, m2, 0.2, 0.4, 5e26, 0.0, 0.0, merger)]
                gen(*binary, 4096, modes=[(2, 2)])
                self.assertAlmostEqual(gen.tf[0, 0, 0], 500.0, delta=5.0)

                freqs = np.geomspace(0.9 * gen.freqs_shaped[0, 0, 0], 0.1, 200_001)
                gen(*binary, len(freqs), freqs=freqs, modes=[(2, 2)], direct=True)
                t = gen.tf[0, 0]
                power = gen.amp[0, 0] ** 2 / get_sensitivity(freqs, sens_fn="LISASens") * freqs
                share = power[(t > 0) & (t < 500)].sum() / power[t > 0].sum()
                self.assertLess(share, 1e-5)


if __name__ == "__main__":
    unittest.main()
