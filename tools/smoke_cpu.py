"""Check an installed CPU wheel of bbhx.

Imports the package, loads the CPU backend, makes one PhenomHM waveform with the TDI
response, and compares two likelihoods with a direct sum: the plain one and the heterodyned
one. Run it with the Python that has the wheel installed:

    python tools/smoke_cpu.py
"""

import gpubackendtools
import lisatools
import numpy as np
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import FDSettings
from lisatools.sensitivity import get_sensitivity
from lisatools.utils.constants import PC_SI, YRSID_SI

import bbhx
from bbhx.likelihood import HeterodynedLikelihood, Likelihood
from bbhx.waveformbuild import BBHWaveformFD

# m1, m2, a1, a2, distance, phi_ref, f_ref, inclination, longitude, latitude, polarisation, t_ref
BINARY = np.array(
    [1e6, 5e5, 0.2, 0.4, 18e9 * PC_SI, 0.0, 0.0, 1.0, 0.6, 0.8, 0.5, 0.8 * YRSID_SI]
)


def main():
    print(f"bbhx {bbhx.__version__} in {bbhx.__file__}")
    print(f"lisatools {lisatools.__version__}, gpubackendtools {gpubackendtools.__version__}")
    assert not bbhx._is_editable, "this is the source tree, not an installed wheel"
    assert bbhx.get_backend("cpu").xp is np

    # The default grid of the orbits takes 2 GB. This one is coarser and exact enough here.
    orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
    waveform = BBHWaveformFD(
        amp_phase_kwargs=dict(run_phenomd=False),
        response_kwargs=dict(orbits=orbits),
        force_backend="cpu",
    )
    dt = 10.0
    f = np.fft.rfftfreq(int(YRSID_SI / dt), dt)[1:]
    settings = dict(modes=[(2, 2)], direct=False, fill=True, squeeze=True, length=1024)

    all_modes = waveform(*BINARY, freqs=f, **{**settings, "modes": None})[0]
    print(f"PhenomHM waveform, all modes: |A| up to {np.abs(all_modes[0]).max():.2e}")
    assert np.isfinite(all_modes).all() and np.abs(all_modes).max() > 0

    # Data that differ from the template
    other = BINARY.copy()
    other[0] *= 1 + 2e-4
    data = waveform(*other, freqs=f, **settings)[0]
    h = waveform(*BINARY, freqs=f, **settings)[0]
    fd = FDSettings(N=len(f) + 1, df=f[0], min_freq=f[0], max_freq=f[-1])
    noise = np.asarray([get_sensitivity(fd, sens_fn=f"{c}1TDISens") for c in "AET"])

    def product(a, b):
        return 4 * f[0] * np.sum((a.conj() * b / noise).real)

    expected = -0.5 * product(data - h, data - h)
    ll = Likelihood(waveform, f, data, noise, force_backend="cpu").get_ll(BINARY, **settings)
    print(f"likelihood: {ll[0]:.6f}, direct sum: {expected:.6f}")
    np.testing.assert_allclose(ll[0], expected, atol=1e-6 * product(h, h))

    heterodyned = HeterodynedLikelihood(
        waveform, f, data, other, 128,
        template_gen_kwargs=dict(modes=settings["modes"]),
        reference_gen_kwargs=dict(modes=settings["modes"]),
        force_backend="cpu",
    )  # fmt: skip
    ll = heterodyned.get_ll(BINARY, **settings)
    print(f"heterodyned likelihood: {ll[0]:.6f}")
    np.testing.assert_allclose(ll[0], expected, rtol=0.01)
    print("CPU wheel ok")


if __name__ == "__main__":
    main()
