"""The frequency-domain response gives the channels of the time-domain response of lisatools."""

import unittest

import numpy as np

from bbhx.utils.constants import YRSID_SI
from bbhx.waveformbuild import BBHWaveformFD
from bbhx.waveforms.phenomhm import PhenomHMAmpPhase
from lisatools.detector import EqualArmlengthOrbits
from lisatools.response.directresponse import pyResponseTDI
from lisatools.sensitivity import get_sensitivity

DAY = 86400.0
DT, N = 10.0, 2**19  # 60 days
START = 0.55 * YRSID_SI
MERGER = START + 52 * DAY
SOURCE = dict(m1=2e6, m2=8e5, chi1z=0.3, chi2z=0.1, distance=3e26)


class TimeDomainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbits = EqualArmlengthOrbits(
            dt=600.0, linear_interp_setup=False, frame="ecliptic", force_backend="cpu")
        cls.waveform = BBHWaveformFD(
            amp_phase_kwargs=dict(run_phenomd=False),
            response_kwargs=dict(TDItag="AET", orbits=cls.orbits), force_backend="cpu")
        source = PhenomHMAmpPhase(force_backend="cpu", run_phenomd=False)
        freqs = np.fft.rfftfreq(N, DT)
        cls.band = np.flatnonzero((freqs > 5e-5) & (freqs < 0.045))
        source(*(np.array([x]) for x in (*SOURCE.values(), 0.0, 0.0, MERGER)), len(cls.band),
               freqs=freqs[cls.band], modes=[(2, 2)], direct=True)
        # the signal starts softly, a few days after the start of the data
        rise = np.clip((source.tf[0, 0] - START - 3 * DAY) / (5 * DAY), 0.0, 1.0)
        keep = rise > 0.0
        cls.band, cls.freqs = cls.band[keep], freqs[cls.band[keep]]
        cls.window = np.sin(0.5 * np.pi * rise[keep]) ** 2
        cls.mode = cls.window * source.amp[0, 0][keep] * np.exp(1j * source.phase[0, 0][keep])
        cls.weight = 4 / (N * DT) / np.array([get_sensitivity(cls.freqs, sens_fn=f"{c}1TDISens") for c in "AE"])

    def in_time(self, spectrum):
        full = np.zeros(N // 2 + 1, dtype=complex)
        full[self.band] = spectrum * np.exp(2j * np.pi * self.freqs * START)
        return np.fft.irfft(full, N) / DT

    def time_domain(self, inc, lam, beta, psi):
        up = np.sqrt(5 / (64 * np.pi)) * (1 + np.cos(inc)) ** 2
        down = np.sqrt(5 / (64 * np.pi)) * (1 - np.cos(inc)) ** 2
        plus = self.in_time(np.conj(self.mode * 0.5 * (up + down)))
        cross = self.in_time(np.conj(self.mode * 0.5j * (up - down)))
        response = pyResponseTDI(1 / DT, N, order=25, tdi="1st generation", orbits=self.orbits,
                                 tdi_chan="XYZ", force_backend="cpu")
        response.get_projections((plus + 1j * cross) * np.exp(2j * psi), lam, beta, t0=START, t_buffer=20000.0)
        X, Y, Z = (np.fft.rfft(x)[self.band] * DT * np.exp(-2j * np.pi * self.freqs * START)
                   for x in response.get_tdi_delays())
        return np.array([(Z - X) / np.sqrt(2), (X - 2 * Y + Z) / np.sqrt(6)])

    def product(self, a, b):
        return np.sum(np.conj(a) * b * self.weight).real

    def test_same_channels_for_two_sky_positions(self):
        for inc, lam, beta, psi in ((0.7, 1.0, 0.3, 0.5), (1.9, 4.2, -0.8, 2.0)):
            with self.subTest(lam=lam):
                time = self.time_domain(inc, lam, beta, psi)
                freq = self.waveform(
                    *SOURCE.values(), 0.0, 0.0, inc, lam, beta, psi, MERGER, freqs=self.freqs,
                    modes=[(2, 2)], direct=True, compress=True, squeeze=True)
                freq = np.asarray(freq).reshape(3, -1)[:2] * self.window
                tt, ff = self.product(time, time), self.product(freq, freq)
                self.assertGreater(tt, 1000.0**2)
                self.assertLess(1 - self.product(time, freq) / np.sqrt(tt * ff), 1e-6)
                self.assertLess(abs(np.sqrt(ff / tt) - 1), 1e-3)


if __name__ == "__main__":
    unittest.main()
