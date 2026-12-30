"""Things that failed, or changed the input, before."""

import unittest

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


if __name__ == "__main__":
    unittest.main()
