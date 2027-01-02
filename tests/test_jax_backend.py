"""The backend ``bbhx_jax``: stellar-mass binaries with the numbers of the C++ code, and the rest says what it lacks."""
import copy
import dataclasses
import importlib.util
import pickle
import subprocess
import sys
import unittest

import numpy as np

import bbhx

HAVE_JAX = importlib.util.find_spec("jax") is not None
DT, NF, NT, T_START = 5.0, 256, 256, 15778800.0


class LightImportTest(unittest.TestCase):
    def test_import_does_not_load_jax(self):
        code = ("import sys, bbhx, bbhx.sobbhcomps\n"
                "assert bbhx.get_backend('cpu').name == 'bbhx_cpu'\n"
                "assert 'jax' not in sys.modules, 'jax'")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])


@unittest.skipUnless(HAVE_JAX, "needs jax")
class TableTest(unittest.TestCase):
    def test_it_loads_and_says_what_it_lacks(self):
        from bbhx.cutils import BBHxBackendMethods

        backend = bbhx.get_backend("jax")
        self.assertEqual(backend.name, "bbhx_jax")
        self.assertIs(pickle.loads(pickle.dumps(copy.deepcopy(backend))), backend)
        own = [s.name for s in dataclasses.fields(BBHxBackendMethods) if s.name in vars(BBHxBackendMethods)["__annotations__"]]
        self.assertIn("waveform_amp_phase_wrap", own)
        for name in own:
            if name.startswith("SOBBH"):
                continue
            with self.assertRaisesRegex(NotImplementedError, f"{name} is not available in the JAX backend of bbhx"):
                getattr(backend, name)()

    def test_the_method_names_are_those_of_cpp(self):
        from bbhx.jax.wrappers import NOT_IN_JAX

        for name in ("SOBBHComputationGroupWrap", "SOBBHTDIonTheFlyWrap"):
            cpp, jax = (getattr(bbhx.get_backend(b), name) for b in ("cpu", "jax"))
            names = {n for n in dir(cpp) if not n.startswith("_") and callable(getattr(cpp, n))}
            names -= {"get_buffer_size"}                              # for the work arrays of the C++ code
            self.assertGreater(len(names), 0)
            self.assertEqual(names - set(dir(jax)), set(), name)
        group = bbhx.get_backend("jax").SOBBHComputationGroupWrap()
        for name in NOT_IN_JAX:
            with self.assertRaisesRegex(NotImplementedError, f"{name} is not available"):
                getattr(group, name)()


@unittest.skipUnless(HAVE_JAX, "needs jax")
class SameNumbersTest(unittest.TestCase):
    """The phase is a difference of millions of radians: the two codes agree to about 1e-8 rad."""

    @classmethod
    def setUpClass(cls):
        from bbhx.sobbhcomps import SOBBHWDMComputations
        from lisatools.detector import ESAOrbits
        from lisatools.domains import WDMSettings

        orbits = ESAOrbits(force_backend="cpu")
        orbits._configure(t_arr=np.arange(-5e4, NF * NT * DT + 5e4, 1000.0) + T_START)
        settings = WDMSettings(NF, NT, DT, t0=T_START, min_freq=5e-3, max_freq=4e-2, min_time=20 * NF * DT,
                               max_time=(NT - 20) * NF * DT, force_backend="cpu")
        cls.cpp, cls.jax = (SOBBHWDMComputations(
            settings, T_START, Nt_sub=64, n_pad=8, N_sparse=256, orbits=orbits, tdi_config="2nd generation",
            force_backend=b) for b in ("cpu", "jax"))
        # m1, m2, s1, s2, distance [pc], f_low, phi_c, inclination, psi, longitude, latitude
        cls.params = np.array([[36.0, 29.0, 0.3, -0.2, 4e7, 0.0120, 0.3, 0.8, 0.5, 1.0, 0.3],
                               [60.0, 55.0, 0.0, 0.5, 4e7, 0.0251, 2.3, 1.8, 1.5, 4.0, -0.8]])
        data = np.zeros((3, int(settings.Nf_active), int(settings.Nt_active)))
        cls.cpp.fill_global_wdm(cls.params, data)
        size, rng = np.abs(data).max(), np.random.default_rng(4)
        data = data + 0.1 * size * rng.normal(size=data.shape)
        inverse = np.zeros((3,) + data.shape)
        inverse[range(3), range(3)] = (1.0 + rng.uniform(size=data.shape[1:])) / size ** 2

        class Holder:
            linear_data_arr, linear_psd_arr = [data.ravel()], [inverse.ravel()]

            def __len__(self):
                return 1

        cls.holder = Holder()
        cls.scale = np.sqrt(np.sum(data ** 2 * inverse[0, 0]))

    def test_amplitude_and_phase(self):
        """At a reference time that is not zero, and after the merger."""
        from lisatools.response.tdionfly import SOBBHTDIonTheFly

        t = T_START + np.linspace(2e3, 3.2e5, 40)
        near = self.params[:1].copy()
        near[0, 5] = 0.3                 # merges within the observation
        for name, params in (("far", self.params), ("near", near)):
            with self.subTest(name):
                cpp, jax = (SOBBHTDIonTheFly(t, 1.3e6, T_START, 1.0, len(params), orbits=self.cpp.orbits,
                                             tdi_config="2nd generation", force_backend=b)(*params.T, return_spline=False)
                            for b in ("cpu", "jax"))
                a, b = (np.asarray(x.tdi_amp) * np.exp(-1j * (np.asarray(x.tdi_phase) + np.asarray(x.phase_ref)[:, None]))
                        for x in (cpp, jax))
                self.assertEqual((a == 0.0).any(), name == "near")
                np.testing.assert_array_equal(a == 0.0, b == 0.0)
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-6 * np.abs(a).max())

    def test_the_source_alone(self):
        """The reference time, and nothing after the merger."""
        from bbhx.jax.sources.sobbh import JaxSOBBHSource

        source, near = JaxSOBBHSource(T_START), self.params[0].copy()
        near[5] = 0.3                    # merges within the day
        self.assertAlmostEqual(float(source.f(T_START, near)), 0.3, places=6)
        self.assertAlmostEqual(float(source.phase(T_START, near)), 2 * near[6] + np.pi, places=9)
        for quantity in (source.amplitude, source.phase, source.f):
            self.assertNotEqual(float(quantity(T_START + 1e3, near)), 0.0)
            self.assertEqual(float(quantity(T_START + 1e6, near)), 0.0)

    def test_inner_products(self):
        remove = self.params.copy()
        remove[:, 0] *= 1.00001
        for half_width in (1, 3):
            terms = []
            for comp in (self.cpp, self.jax):
                comp.get_ll_wdm(self.params, self.holder, m_band_half_width=half_width)
                terms.append([np.array(x) for x in (comp.h_h_out, comp.d_h_out)]
                             + [np.array(x) for x in comp.get_swap_ll_wdm(self.params, remove, self.holder,
                                                                          m_band_half_width=half_width)[2:]])
            h_h = terms[0][0]
            self.assertGreater(h_h.min(), 1.0)
            np.testing.assert_allclose(terms[1][0], h_h, rtol=1e-9)
            for cpp, jax in zip(*terms):
                self.assertLess((np.abs(jax - cpp) / (self.scale * np.sqrt(h_h))).max(), 1e-7)

    def test_gradient_and_second_derivatives(self):
        gradient = np.asarray(self.jax.get_ll_grad_wdm(self.params, self.holder))
        second = np.asarray(self.jax.hessian_wdm(self.params, self.holder))
        # the error bar of one parameter alone, or less where four days of data hardly measure it
        unit = np.minimum(1.0 / np.sqrt(np.abs(np.einsum("bii->bi", second))),
                          [1.0, 1.0, 0.1, 0.1, 1e7, 1e-6, 0.1, 0.1, 0.1, 0.1, 0.1])
        for i in range(11):
            def difference(call):
                def moved(k):
                    p = self.params.copy()
                    p[:, i] += k * 0.03 * unit[:, i]
                    return np.array(call(p, self.holder))
                return (8 * (moved(1) - moved(-1)) - moved(2) + moved(-2)) / (12 * 0.03)
            np.testing.assert_allclose(gradient[:, i] * unit[:, i], difference(self.cpp.get_ll_wdm),
                                       rtol=0, atol=1e-5, err_msg=f"parameter {i}")
            np.testing.assert_allclose(second[:, i] * unit * unit[:, i, None],
                                       difference(self.jax.get_ll_grad_wdm) * unit,
                                       rtol=0, atol=1e-5, err_msg=f"parameter {i}")
        with self.assertRaises(NotImplementedError):
            self.cpp.get_ll_grad_wdm(self.params, self.holder)


if __name__ == "__main__":
    unittest.main()
