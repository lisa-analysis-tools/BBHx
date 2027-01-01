"""PhenomHM of this package against LALSimulation: the amplitude with its units, and the phase."""

import unittest

import numpy as np

from bbhx.waveforms.phenomhm import PhenomHMAmpPhase

try:
    import lal
    import lalsimulation
except ImportError:
    lal = lalsimulation = None

DISTANCE = 5e26  # m
FREQS = np.array([1e-3, 5e-3, 1.5e-2])

# Amplitude of the modes at FREQS for 1e6 and 5e5 solar masses with the spins 0.2 and 0.4, from
# LALSimulation 7.0.1 (lalsuite 8.0.2). `PhenomHMTest.lal_mode` made them.
RECORDED = {
    (2, 2): [2.934394606512e-15, 4.014481784107e-16, 1.787664390770e-17],
    (2, 1): [6.783097045072e-17, 1.916613582816e-17, 2.953670845118e-19],
    (3, 3): [2.543107028639e-16, 5.786505635232e-17, 3.235953557303e-17],
    (3, 2): [2.242190078173e-17, 9.556105904382e-18, 8.423442228553e-18],
    (4, 4): [6.209059845850e-17, 2.423396186461e-17, 1.623780858844e-17],
    (4, 3): [3.039128207085e-18, 2.012341921601e-18, 2.128719987681e-18],
}


def amplitude_and_phase(m1, m2, a1, a2, mode, freqs):
    gen = PhenomHMAmpPhase(force_backend="cpu", run_phenomd=False)
    zero = np.zeros(1)
    binary = [np.array([x]) for x in (m1, m2, a1, a2, DISTANCE)]
    gen(*binary, zero, zero, zero, len(freqs), freqs=freqs, modes=[mode], direct=True)
    return gen.amp[0, 0].copy(), gen.phase[0, 0].copy()


class PhenomHMTest(unittest.TestCase):
    def lal_mode(self, m1, m2, a1, a2, mode, freqs, inc=0.9):
        """One mode, amplitude times exp(-i phase), from the plus polarization at the inclination ``inc``."""
        settings, modes = lal.CreateDict(), lalsimulation.SimInspiralCreateModeArray()
        lalsimulation.SimInspiralModeArrayActivateMode(modes, *mode)
        lalsimulation.SimInspiralWaveformParamsInsertModeArray(settings, modes)
        sequence = lal.CreateREAL8Sequence(len(freqs))
        sequence.data = freqs
        plus, _ = lalsimulation.SimInspiralChooseFDWaveformSequence(
            0.0, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0.0, 0.0, a1, 0.0, 0.0, a2, 0.0,
            DISTANCE, inc, settings, lalsimulation.IMRPhenomHM, sequence,
        )
        ell, m = mode
        up = lal.SpinWeightedSphericalHarmonic(inc, 0.0, -2, ell, m)
        down = (-1) ** ell * np.conj(lal.SpinWeightedSphericalHarmonic(inc, 0.0, -2, ell, -m))
        return plus.data.data / abs(0.5 * (up + down))

    def test_amplitudes_are_the_recorded_ones(self):
        for mode, recorded in RECORDED.items():
            with self.subTest(mode=mode):
                amplitude, _ = amplitude_and_phase(1e6, 5e5, 0.2, 0.4, mode, FREQS)
                np.testing.assert_allclose(amplitude, recorded, rtol=1e-8)

    @unittest.skipIf(lal is None, "needs lalsuite")
    def test_amplitude_and_phase_are_those_of_lal(self):
        for binary in ((1e6, 5e5, 0.2, 0.4), (3e6, 4e5, -0.5, 0.8), (6e5, 5.9e5, 0.0, 0.0)):
            total = (binary[0] + binary[1]) * lal.MTSUN_SI
            freqs = np.arange(3e-3, 0.19, 1e-4) / total
            for mode in RECORDED:
                with self.subTest(binary=binary, mode=mode):
                    amplitude, phase = amplitude_and_phase(*binary, mode, freqs)
                    lal_mode = self.lal_mode(*binary, mode, freqs)
                    np.testing.assert_allclose(amplitude, np.abs(lal_mode), rtol=1e-9)
                    # the two may differ by a reference phase and a reference time
                    rest = np.unwrap(np.angle(np.exp(1j * phase) * lal_mode))
                    rest -= np.polyval(np.polyfit(freqs, rest, 1), freqs)
                    np.testing.assert_allclose(rest, 0.0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
