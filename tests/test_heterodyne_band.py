"""The heterodyned likelihood with data that end inside the signal."""

import unittest

import numpy as np

from bbhx.likelihood import HeterodynedLikelihood, Likelihood
from bbhx.utils.constants import PC_SI
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits

DAY = 86400.0
ONE_MODE = dict(modes=[(2, 2)])


class EndOfTheDataTest(unittest.TestCase):
    def test_it_follows_the_direct_likelihood(self):
        orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
        waveform = BBHWaveformFD(amp_phase_kwargs=dict(run_phenomd=False),
                                 response_kwargs=dict(orbits=orbits), force_backend="cpu")
        options = dict(**ONE_MODE, direct=False, fill=True, squeeze=True, length=8096)
        binary = np.array([1e6, 5e5, 0.2, 0.4, 18e9 * PC_SI, 0.3, 0.0, 1.0, 0.6, 0.8, 0.5, 30 * DAY])
        near = np.tile(binary, (3, 1))
        near[:, 0] *= 1 + np.array([0.0, 1e-5, 3e-5])
        for end in (0.003, 0.01, 0.05):  # Hz; the ringdown is at about 0.012
            with self.subTest(end=end):
                freqs = np.arange(1, int(end * 40 * DAY)) / (40 * DAY)
                data = np.asarray(waveform(*binary, freqs=freqs, **options)).reshape(3, -1)
                fast = HeterodynedLikelihood(
                    waveform, freqs, data, binary, 128, template_gen_kwargs=dict(ONE_MODE),
                    reference_gen_kwargs=dict(ONE_MODE), force_backend="cpu")
                noise = np.array([fast.sens_mat[i] for i in range(3)])
                direct = Likelihood(waveform, freqs, data, noise, force_backend="cpu")
                np.testing.assert_allclose(
                    fast.get_ll(near.T, **options), direct.get_ll(near.T, **options), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
