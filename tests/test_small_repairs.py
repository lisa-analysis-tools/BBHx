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
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import FDSettings
from lisatools.sensitivity import AET1SensitivityMatrix, get_sensitivity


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


class MessagesTest(unittest.TestCase):
    """The errors say what to do."""

    @classmethod
    def setUpClass(cls):
        orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
        cls.gen = BBHWaveformFD(response_kwargs=dict(orbits=orbits), force_backend="cpu")
        cls.binary = np.array([1e6, 5e5, 0.2, 0.4, 5.6e26, 0.0, 0.0, 1.0, 0.6, 0.8, 0.5, 1.6e7])
        cls.freqs = 1e-5 * np.arange(1, 2001)

    def test_no_frequencies(self):
        with self.assertRaisesRegex(ValueError, "Give freqs"):
            self.gen(*self.binary, length=256)

    def test_the_time_of_the_merger_in_years(self):
        binary = self.binary.copy()
        binary[11] = 0.5
        with self.assertRaisesRegex(ValueError, "in seconds"):
            self.gen(*binary, freqs=self.freqs, length=256)

    def test_the_shapes_of_a_likelihood(self):
        data = self.gen(*self.binary, freqs=self.freqs, length=256, fill=True)[0]
        with self.assertRaisesRegex(ValueError, r"\(3, 2000\)"):
            Likelihood(self.gen, self.freqs, data, np.ones(2000), force_backend="cpu")
        noise = AET1SensitivityMatrix(FDSettings(N=2001, df=self.freqs[1] - self.freqs[0]))
        like = Likelihood(self.gen, self.freqs, data, np.ones((3, 2000)), force_backend="cpu")
        fast = HeterodynedLikelihood(
            self.gen, self.freqs, data, self.binary, 128, sens_mat=noise, force_backend="cpu")
        table = np.tile(self.binary, (5, 1))  # one row for each binary
        for get_ll in (lambda x: like.get_ll(x, length=256), fast.get_ll):
            self.assertEqual(get_ll(table.T).shape, (5,))
            with self.assertRaisesRegex(ValueError, r"pass params\.T"):
                get_ll(table)

    def test_data_that_start_at_a_higher_frequency(self):
        # one harmonic: there the fast likelihood is good to 1e-3
        kwargs = dict(modes=[(2, 2)], length=1024)
        grid = 1e-6 * np.arange(1, 20001)
        signal = self.gen(*self.binary, freqs=grid, fill=True, **kwargs)[0, 0]
        first = np.flatnonzero(signal)[0]
        # inside the signal, at its first frequency, and one frequency below
        for start in (300, first, first - 1):
            with self.subTest(start=start):
                freqs = grid[start:]
                data = self.gen(*self.binary, freqs=freqs, fill=True, **kwargs)[0]
                psd = np.array([
                    get_sensitivity(freqs, sens_fn=f"{c}1TDISens", model="scirdv1") for c in "AET"])
                noise = AET1SensitivityMatrix(FDSettings(N=20001, df=1e-6), model="scirdv1")
                fast = HeterodynedLikelihood(
                    self.gen, freqs, data, self.binary, 512, template_gen_kwargs=dict(modes=[(2, 2)]),
                    reference_gen_kwargs=dict(kwargs), sens_mat=noise, force_backend="cpu")
                moved = self.binary.copy()
                moved[0] *= 1 + 1e-4
                exact = Likelihood(self.gen, freqs, data, psd, force_backend="cpu").get_ll(moved, **kwargs)
                self.assertLess(exact[0], -0.1)
                np.testing.assert_allclose(fast.get_ll(moved), exact, rtol=1e-3)

    def test_it_says_which_noise_it_takes(self):
        freqs = np.arange(1, 1000) * 1e-5
        with self.assertWarnsRegex(UserWarning, "sangria"):
            HeterodynedLikelihood(one_signal, freqs, one_signal(freqs=freqs), np.ones(1), 16, force_backend="cpu")

    def test_frequencies_that_are_no_multiples_of_their_spacing(self):
        freqs = self.freqs + 3e-6
        data = self.gen(*self.binary, freqs=freqs, length=256, fill=True)[0]
        with self.assertRaisesRegex(ValueError, "multiples of their spacing"):
            HeterodynedLikelihood(self.gen, freqs, data, self.binary, 128, force_backend="cpu")


class LoudBuffer(HeterodynedLikelihood):
    """A template that has the size ``edge`` at every frequency of the outer buffer."""

    xp = np
    like_gen = staticmethod(lambda *args: None)  # nothing from the heterodyned band

    def __init__(self, edge, buffer_ends=(True, True)):
        self.buffer_ends = buffer_ends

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

    def test_it_is_not_rejected_where_the_data_end(self):
        # there is nothing beyond: the log-likelihood has every frequency of the data
        np.testing.assert_allclose(LoudBuffer(1.0, (False, False)).get_ll([1.0]), -1/2 * (1.0 - 48.0))
        for buffer_ends in ((True, False), (False, True)):
            np.testing.assert_allclose(LoudBuffer(1.0, buffer_ends).get_ll([1.0]), -5e299)

    def test_which_ends_of_the_buffer_are_ends_of_the_data(self):
        freqs = np.arange(1, 1000) * 1e-5  # the signal is between the indices 99 and 499
        for first, last, buffer, expected in ((0, 999, 20, (True, True)), (95, 999, 20, (False, True)),
                                              (0, 510, 20, (True, False)), (0, 300, 20, (True, False)),
                                              (200, 999, 20, (False, True)), (0, 999, 4000, (False, False))):
            with self.subTest(first=first, last=last, buffer=buffer):
                part = freqs[first:last]
                like = HeterodynedLikelihood(one_signal, part, one_signal(freqs=part), np.ones(1), 16,
                                             outer_buffer=buffer, force_backend="cpu")
                self.assertEqual(like.buffer_ends, expected)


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


if __name__ == "__main__":
    unittest.main()
