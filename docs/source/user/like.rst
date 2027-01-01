Likelihood Methods
~~~~~~~~~~~~~~~~~~~~~~~~~~

There are two ways to the same number, the log-likelihood :math:`-\frac12 \langle d-h|d-h\rangle`:

* :class:`~bbhx.likelihood.Likelihood` adds up all frequencies of the data. Take it for a few templates, and
  to check the other one.
* :class:`~bbhx.likelihood.HeterodynedLikelihood` is for a sampler, which needs hundreds of thousands of templates
  close to one place. It compares the data once with a *reference* template, for example the best one so far.
  Close to it, the ratio of a template and the reference changes slowly with the frequency, so some hundred
  frequencies are enough. It is more than a hundred times faster, and its log-likelihood is off by a few per
  cent if the template has several harmonics. Give it the noise of your data as ``sens_mat``: without it, it takes
  the noise model ``"sangria"`` without the galactic binaries.

The first tutorial, :doc:`/bbhx_tutorial`, shows both.

The likelihood classes take a template generator with the
:class:`~bbhx.waveformbuild.BBHWaveformFD` call signature. Their ``get_ll`` method
evaluates a parameter array in the parameter order of that generator. The array has
shape ``(num_params, num_bin_all)`` for :class:`~bbhx.likelihood.Likelihood` and
:class:`~bbhx.likelihood.HeterodynedLikelihood`, and ``(num_bin_all, num_params)`` for
:class:`~bbhx.likelihood.NewHeterodynedLikelihood`.

``phase_maximize=True`` gives the phase-maximized log-likelihood (it uses
:math:`|\langle d|h\rangle|`). ``return_extracted_snr=True`` adds the extracted SNR as a
second column.

Direct Likelihood Computation
*******************************

.. autoclass:: bbhx.likelihood.Likelihood
    :members:
    :show-inheritance:
    :inherited-members:

Heterodyned Likelihood Computation
*************************************

.. autoclass:: bbhx.likelihood.HeterodynedLikelihood
    :members:
    :show-inheritance:
    :inherited-members:

Multi-reference Heterodyned Likelihood (GPU only)
***************************************************

:class:`~bbhx.likelihood.NewHeterodynedLikelihood` gives each reference template its own
sparse grid and summary constants. It runs only on a CUDA backend, which must be passed
explicitly (``force_backend``).

.. autoclass:: bbhx.likelihood.NewHeterodynedLikelihood
    :members:
    :show-inheritance:

Helper
*******

.. autofunction:: bbhx.likelihood.searchsorted2d_vec
