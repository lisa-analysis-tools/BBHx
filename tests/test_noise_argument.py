"""The noise of the likelihoods: a noise matrix of lisatools, or an array with the spectral density."""

import numpy as np
import pytest

from bbhx.likelihood import HeterodynedLikelihood, Likelihood
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import FDSettings
from lisatools.sensitivity import (
    AET1SensitivityMatrix,
    SensitivityMatrix,
    XYZ1SensitivityMatrix,
    get_sensitivity,
)

DF = 1e-5
FREQS = DF * np.arange(1, 2001)
BINARY = np.array([1e6, 5e5, 0.2, 0.4, 5.6e26, 0.0, 0.0, 1.0, 0.6, 0.8, 0.5, 1.6e7])
MODEL = dict(model="scirdv1")


@pytest.fixture(scope="module")
def waveform():
    orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
    return BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")


def density(freqs):
    return np.array([get_sensitivity(freqs, sens_fn=f"{c}1TDISens", **MODEL) for c in "AET"])


def matrix(**kwargs):
    return AET1SensitivityMatrix(FDSettings(N=2001, df=DF, force_backend="cpu", **kwargs), **MODEL)


@pytest.fixture(scope="module", params=["direct", "heterodyned"])
def make(request, waveform):
    """Both classes with the same arguments: ``make(noise, freqs)`` gives the log-likelihood of two binaries."""

    def likelihood(noise, freqs=FREQS):
        data = waveform(*BINARY, freqs=freqs, length=1024, fill=True)[0]
        near = np.tile(BINARY[:, None], 2)
        near[0, 1] *= 1 + 1e-4
        if request.param == "direct":
            return Likelihood(waveform, freqs, data, noise, force_backend="cpu").get_ll(near, length=1024)
        return HeterodynedLikelihood(
            waveform, freqs, data, BINARY, 128, sens_mat=noise, force_backend="cpu"
        ).get_ll(near)

    return likelihood


def test_matrix_and_array_give_the_same(make):
    expected = make(density(FREQS))
    assert expected[1] < expected[0] - 0.1
    np.testing.assert_allclose(make(matrix()), expected, rtol=1e-10, atol=1e-9)
    # a matrix of numbers, on the frequencies of the data
    numbers = SensitivityMatrix(matrix(min_freq=0.5 * DF).basis_settings, density(FREQS))
    np.testing.assert_allclose(make(numbers), expected, rtol=1e-10, atol=1e-9)


def test_matrix_on_other_frequencies(make):
    """The matrix is evaluated where the data are, and the caller's one stays as it is."""
    noise = AET1SensitivityMatrix(FDSettings(N=50, df=1e-3, force_backend="cpu"), **MODEL)
    before = np.array(noise[:])
    np.testing.assert_allclose(make(noise, FREQS[300:]), make(density(FREQS[300:]), FREQS[300:]), rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(noise[:], before)


def test_noise_that_does_not_fit(make):
    with pytest.raises(ValueError, match="inverse"):
        make(1 / density(FREQS))
    with pytest.raises(ValueError, match="independent noise"):
        make(XYZ1SensitivityMatrix(FDSettings(N=2001, df=DF, force_backend="cpu"), **MODEL))
    with pytest.raises(ValueError, match="other frequencies"):
        make(SensitivityMatrix(FDSettings(N=100, df=DF, force_backend="cpu"), density(DF * np.arange(1, 101))))
    with pytest.raises(ValueError, match="shape"):
        make(density(FREQS[:-1]))


def test_data_from_the_frequency_zero(waveform):
    """The noise matrix is not finite there. That frequency gets no weight."""
    freqs = DF * np.arange(0, 2001)
    data = np.zeros((3, 2001), dtype=complex)
    data[:, 1:] = waveform(*BINARY, freqs=FREQS, length=1024, fill=True)[0]
    like = Likelihood(waveform, freqs, data, matrix(), force_backend="cpu")
    assert np.isfinite(like.d_d) and like.noise_factors[0] == 0.0
