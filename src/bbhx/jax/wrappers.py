"""The two classes of the backend ``bbhx_jax`` with the interface of the C++ ones.

They only name the source, :class:`~bbhx.jax.sources.sobbh.JaxSOBBHSource`, and give the methods their
names. The work is done in lisatools, by functions that take any source
(:mod:`lisatools.jax.response.tdi_on_the_fly`, :mod:`lisatools.jax.wdm.chunked_het`).
"""
from __future__ import annotations

from lisatools.jax.backend import not_in_jax
from lisatools.jax.response.tdi_on_the_fly import TDIonTheFlyWrapJAX
from lisatools.jax.wdm.computation_group import WDMHetComputationGroupJAX

from .sources.sobbh import JaxSOBBHSource


class SOBBHTDIonTheFlyWrapJAX(TDIonTheFlyWrapJAX):
    """JAX analog of the C++ ``SOBBHTDIonTheFlyWrap``."""

    _source_cls = JaxSOBBHSource


class SOBBHComputationGroupWrapJAX(WDMHetComputationGroupJAX):
    """JAX analog of the C++ ``SOBBHComputationGroupWrap``.

    It has the chunked heterodyne, and the first and second derivatives, which C++ does not have. The
    methods in :data:`NOT_IN_JAX` raise ``NotImplementedError`` when they are called.
    """

    _source_cls = JaxSOBBHSource

    sobbh_wdm_het_get_ll = WDMHetComputationGroupJAX.wdm_het_get_ll
    sobbh_wdm_het_swap_ll = WDMHetComputationGroupJAX.wdm_het_swap_ll
    sobbh_wdm_het_fill_global = WDMHetComputationGroupJAX.wdm_het_fill_global
    sobbh_wdm_het_get_ll_grad = WDMHetComputationGroupJAX.wdm_het_get_ll_grad
    sobbh_wdm_het_swap_ll_grad = WDMHetComputationGroupJAX.wdm_het_swap_ll_grad
    sobbh_wdm_het_hessian = WDMHetComputationGroupJAX.wdm_het_hessian


#: The methods of the C++ class that have no JAX version.
NOT_IN_JAX = (
    "sobbh_wdm_het_get_fstat_ll",
    "sobbh_signal_het_fill_global_in_kernel",
    "sobbh_signal_het_get_ll",
    "sobbh_signal_het_get_ll_in_kernel",
    "sobbh_signal_het_get_ll_sparse",
)


for _name in NOT_IN_JAX:
    setattr(SOBBHComputationGroupWrapJAX, _name, not_in_jax(_name, "bbhx"))
