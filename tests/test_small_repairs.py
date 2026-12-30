"""Things that failed, or changed the input, before."""

import inspect
import unittest
from unittest import mock

import numpy as np

import bbhx
import bbhx.cutils
from bbhx.likelihood import HeterodynedLikelihood, Likelihood, NewHeterodynedLikelihood
from bbhx.response.fastfdresponse import LISATDIResponse
from bbhx.waveformbuild import BBHWaveformFD, TemplateInterpFD
from bbhx.waveforms.phenomhm import PhenomHMAmpPhase


class BackendTest(unittest.TestCase):
    def test_has_backend_takes_the_names_of_get_backend(self):
        self.assertTrue(bbhx.has_backend("cpu"))
        cuda = any(bbhx.has_backend(f) for f in ("cuda13x", "cuda12x", "cuda11x"))
        for name in ("cuda", "gpu", "bbhx_cuda"):
            self.assertEqual(bbhx.has_backend(name), cuda)

    def test_first_backend_of_a_list_or_of_one_name(self):
        for names in ("cpu", ["cpu"], ["bbhx_cpu"], ["cuda12x", "cpu"]):
            with self.subTest(names=names):
                self.assertIn(bbhx.get_first_backend(names).name, ("bbhx_cpu", "bbhx_cuda12x"))

    def test_the_loaders_raise_what_the_registry_catches(self):
        from gpubackendtools.gpubackendtools import BackendUnavailableException, MissingDependencies
        self.assertIs(bbhx.cutils.BackendUnavailableException, BackendUnavailableException)
        self.assertIs(bbhx.cutils.MissingDependencies, MissingDependencies)


class CitationTest(unittest.TestCase):
    def test_every_class_has_its_papers(self):
        for cls in (Likelihood, HeterodynedLikelihood, NewHeterodynedLikelihood, LISATDIResponse,
                    BBHWaveformFD, TemplateInterpFD, PhenomHMAmpPhase):
            with self.subTest(cls=cls.__name__):
                self.assertIn("@article{Katz:2020hku", cls.citation.fget(None))


class InputTest(unittest.TestCase):
    def test_swapped_bodies_leave_the_input_alone(self):
        gen = PhenomHMAmpPhase(force_backend="cpu", run_phenomd=False)
        rest = (np.full(1, 1e26), np.zeros(1), np.zeros(1), np.full(1, 1e7), 128)
        light_first = [np.array([x]) for x in (3e5, 1e6, 0.1, 0.4)]
        before = [x.copy() for x in light_first]
        gen(*light_first, *rest)
        amp = np.array(gen.amp)
        for now, then in zip(light_first, before):
            np.testing.assert_array_equal(now, then)
        gen(*[np.array([x]) for x in (1e6, 3e5, 0.4, 0.1)], *rest)
        np.testing.assert_array_equal(amp, np.array(gen.amp))


class LoudBuffer(HeterodynedLikelihood):
    """A template that has the size ``edge`` at every frequency of the outer buffer."""

    xp = np
    like_gen = staticmethod(lambda *args: None)  # nothing from the heterodyned band

    def __init__(self, edge):
        def template(*params, **kwargs):
            return np.full((1, 3, 4), edge, dtype=complex)

        template.num_bin_all = 1
        self.template_gen, self.template_gen_kwargs = template, {}
        self.freqs = self.outer_freqs = np.linspace(1.0, 2.0, 4)
        self.h0_sparse, self.data_constants = np.ones((1, 3, 4), dtype=complex), None
        self.df, self.reference_d_d = 1.0, 1.0
        self.S_n_outer, self.d_outer = np.ones((3, 4)), np.full((3, 4), edge, dtype=complex)


class BufferTest(unittest.TestCase):
    def test_a_template_loud_at_the_end_of_the_buffer_is_rejected(self):
        # with phase maximization it used to get +1.5e300, the best value of all
        for phase_maximize in (False, True):
            with self.subTest(phase_maximize=phase_maximize):
                ll = LoudBuffer(1.0).get_ll([1.0], phase_maximize=phase_maximize)
                np.testing.assert_allclose(ll, -5e299)
                ll = LoudBuffer(1e-3).get_ll([1.0], phase_maximize=phase_maximize)
                np.testing.assert_allclose(ll, -0.5, atol=1e-3)


def one_signal(*params, freqs, **kwargs):
    """A flat signal in three channels between 1 and 5 mHz."""
    inside = (freqs > 1e-3 * (1 - 1e-9)) & (freqs < 5e-3 * (1 + 1e-9))
    return np.where(inside, 1.0 + 0.0j, 0.0) * np.ones((3, 1))


class DefaultArgumentsTest(unittest.TestCase):
    def test_objects_do_not_share_their_default_arguments(self):
        freqs = np.arange(1, 1000) * 1e-5

        def make():
            return HeterodynedLikelihood(
                one_signal, freqs, one_signal(freqs=freqs), np.ones(1), 16, force_backend="cpu")

        first, second = make(), make()
        first.template_gen_kwargs["modes"] = first.reference_gen_kwargs["modes"] = [(3, 3)]
        for other in (second, make()):
            self.assertNotIn("modes", other.template_gen_kwargs)
            self.assertNotIn("modes", other.reference_gen_kwargs)

    def test_no_argument_has_a_list_or_a_dictionary_as_default(self):
        for function in (BBHWaveformFD.__init__, BBHWaveformFD.__call__,
                         HeterodynedLikelihood.__init__, HeterodynedLikelihood.init_heterodyne_info,
                         NewHeterodynedLikelihood.__init__, NewHeterodynedLikelihood.init_heterodyne_info):
            for name, argument in inspect.signature(function).parameters.items():
                with self.subTest(function=function.__qualname__, argument=name):
                    self.assertNotIsInstance(argument.default, (dict, list))


class CupyTimesTest(unittest.TestCase):
    def test_a_device_array_for_the_observation_times_is_refused(self):
        # a stand-in for a GPU: its arrays are those of numpy
        gen = mock.Mock(xp=np, backend=mock.Mock(uses_gpu=True))
        for name in ("t_obs_start", "t_obs_end"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name + ".*CuPy"):
                BBHWaveformFD.__call__(gen, *np.ones(12), **{name: np.ones(1)})


class PhentaxGridTest(unittest.TestCase):
    """``mbhphentax``: a time grid that does not begin where it was asked to is an error."""

    def _signal(self, first):
        from bbhx.mbhphentax import IMRPhenomTHMWaveform

        n, dt, merger = 100, 10.0, 800.0
        gen = object.__new__(IMRPhenomTHMWaveform)     # without phentax
        times = first - merger + dt * np.arange(n)
        ones = np.ones((1, n))
        gen.Tobs, gen.dt, gen._N, gen.pad_zeros = n * dt, dt, n, True
        gen._phentax = mock.Mock()
        gen._phentax.compute_polarizations.return_value = (times[None], ones > 0, ones, 2 * ones)
        return gen(1e6, 5e5, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 1.0, 1.0, merger)

    def test_the_grid_that_was_asked_for(self):
        np.testing.assert_array_equal(self._signal(first=0.0), np.full(100, 1 + 2j))

    def test_a_grid_that_begins_elsewhere(self):
        with self.assertRaisesRegex(RuntimeError, "4.0 s away.*PhenomTHMTDIWaveform"):
            self._signal(first=4.0)


if __name__ == "__main__":
    unittest.main()
