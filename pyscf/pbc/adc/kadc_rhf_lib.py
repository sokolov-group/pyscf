# Copyright 2014-2022 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Terrence Stahl <terrencestahl@gmail.com>
#         Ning-Yuan Chen <cny003@outlook.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

"""Packed vectors and matrix actions for restricted periodic ADC."""

from functools import partial

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.lib.parameters import LOOSE_ZERO_TOL
from pyscf.pbc import tools
from pyscf.pbc.adc.kadc_momentum import (
    MomentumContractions, iter_kpoint_batches,
)


# Explicit optimize= arguments override the default for individual calls.
einsum = partial(lib.einsum, optimize=True)


@property
def n_singles(self):
    """Number of packed singles entries, including padding."""
    return int(np.prod(self.singles_shape))


@property
def n_doubles(self):
    """Number of packed doubles entries, including padding."""
    return int(np.prod(self.doubles_shape))


def vector_size(self):
    """Number of entries in a packed singles-then-doubles vector."""
    return self.n_singles + self.n_doubles


def start_sigma(singles, trial, singles_shape, doubles_shape, dtype,
                *, zero_doubles=False):
    """Apply the singles block and expose views of a two-block response.

    Args:
        singles (ndarray): Square singles block at one external momentum
            or transfer. Its row count determines the packing boundary.
        trial (ndarray): Flat Davidson trial vector in C order.
        singles_shape, doubles_shape (tuple): ADC-type-specific tensor axes.
        dtype: Output dtype, including any required complex promotion.
        zero_doubles (bool): Clear the doubles output before accumulation.
            Leave False only when the caller overwrites every doubles row.

    Returns:
        tuple: Flat sigma, trial singles and doubles, then sigma singles
        and doubles. The last two arrays share storage with sigma. Treat
        the trial views as read-only. The caller adds sector-specific
        couplings and applies any overall sign.
    """
    split = singles.shape[0]
    sigma = np.empty(trial.size, dtype=dtype)
    r1 = trial[:split].reshape(singles_shape)
    r2 = trial[split:].reshape(doubles_shape)
    sigma1 = sigma[:split].reshape(singles_shape)
    sigma2 = sigma[split:].reshape(doubles_shape)
    np.matmul(singles, trial[:split], out=sigma[:split])
    if zero_doubles:
        sigma2.fill(0)
    return sigma, r1, r2, sigma1, sigma2


def renormalize_eigenvectors(self, kshift, U, nroots=None, *, copy=False):
    """Normalize the root columns using the solver metric.

    Set copy=True to keep the input intact and promote it to a floating
    or complex dtype before normalization.
    """
    if nroots is None:
        nroots = self.nroots
    if U.shape != (self.vector_size(), nroots):
        raise ValueError(
            'Eigenvectors must have shape (vector_size, nroots).')
    if copy:
        U = np.array(U, dtype=np.result_type(U, float), order='F')
    for column in U.T:
        norm_sq = self._metric_overlap(kshift, column, column).real
        if norm_sq <= LOOSE_ZERO_TOL:
            raise ValueError('Cannot normalize a zero-norm ADC vector.')
        column /= np.sqrt(norm_sq)
    return U


def build_sigma_contraction(adc, eris, shift, singles, *, stream):
    """Prepare repeated IP or EA contractions at one external momentum.

    Reserve up to 20% of free memory for batches and 10% for cached
    integrals. Stream individual blocks if even one assignment exceeds
    the batch budget. The stream callback applies the IP or EA terms
    for the selected ADC order.

    The returned callable takes a packed trial vector. It returns the
    uncorrected product and views of the trial and result doubles so
    each ADC type can apply its finite-size correction and energy sign.
    """
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    method = adc.method
    extended = method in ('adc(2)-x', 'adc(3)')
    # Budget gathered orbital blocks, exchange partners and intermediates.
    block_size = adc.n_singles**2 * nocc * nvir
    if extended:
        ladder_size = adc.n_singles**4
        block_size = max(block_size, nocc**2 * nvir**2, ladder_size)
    if method == 'adc(3)':
        block_size = max(block_size, nocc**3 * nvir, nocc * nvir**3)
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    bytes_per_assignment = 512 + 16 * 24 * block_size
    batch_size = int(min(128e6, available * 0.2) // bytes_per_assignment)
    streaming = batch_size < 1
    if not streaming:
        batch_size = min(batch_size, adc.momentum_chunk_size or batch_size)
        context = MomentumContractions(
            adc, eris, shift, t1=adc.t1 or (None, None),
            t2=adc.t2 or (None, None), cache_bytes=int(available * 0.1))
    singles_shape = adc.singles_shape
    doubles_shape = adc.doubles_shape

    def contract(trial):
        dtype = np.result_type(singles, trial, complex)
        sigma_vector, r1, r2, sigma1, sigma2 = start_sigma(
            singles, trial, singles_shape, doubles_shape, dtype,
            zero_doubles=streaming)
        if streaming:
            stream(adc, eris, shift, r1, r2, sigma1, sigma2, method)
        else:
            for pair in iter_kpoint_batches(nkpts, 2, batch_size):
                adc._apply_adc2_terms(context, *pair, r1, r2, sigma1, sigma2)
            if extended:
                for triple in iter_kpoint_batches(nkpts, 3, batch_size):
                    adc._apply_doubles_interaction(
                        context, *triple, r2, sigma2)
                    if method == 'adc(3)':
                        adc._apply_third_order_coupling(
                            context, *triple, r1, r2, sigma1, sigma2)
        return sigma_vector, r2, sigma2

    return contract


def charged_matrix_action(adc, kshift, imds=None, eris=None):
    """Prepare the IP/EA matrix action and its Davidson diagonal."""
    if eris is None:
        eris = adc.ao2mo()
    if imds is None:
        imds = adc.get_imds(eris=eris, kshift=kshift)
    return adc.matvec(kshift, imds, eris), adc.get_diag(kshift, imds, eris)


def mask_charged_padding(adc, singles, doubles, kshift, const=0.0,
                         *, inplace=False):
    """Fill padded configurations on copies unless inplace is requested."""
    if not inplace:
        singles, doubles = singles.copy(order='K'), doubles.copy(order='K')
    nocc = np.asarray(adc.get_nocc(per_kpoint=True))
    nvir = np.asarray(adc.get_nmo(per_kpoint=True)) - nocc
    # KMP2 pads occupied orbitals at the end and virtual orbitals at the start.
    occupied = [slice(n, None) for n in nocc]
    virtual = [slice(n) for n in nvir.max() - nvir]
    repeated, spectator = (occupied, virtual) if adc._charged_sign < 0 else (
        virtual, occupied)
    singles[repeated[kshift]] = const
    partners = adc.khelper.kconserv[kshift]
    for outer, spectator_padding in enumerate(spectator):
        doubles[outer, :, spectator_padding] = const
        for inner, repeated_padding in enumerate(repeated):
            partner = partners[inner, outer]
            block = doubles[outer, inner]
            block[:, repeated_padding] = const
            block[:, :, repeated[partner]] = const
    return singles, doubles


def project_charged_guess(adc, vector, kshift):
    """Remove padded configurations from a writable Davidson guess."""
    split = adc.n_singles
    adc._mask_frozen(vector[:split], vector[split:].reshape(adc.doubles_shape),
                     kshift, inplace=True)


def charged_metric_overlap(adc, kshift, left, right):
    """Evaluate the charged spin metric with hole or particle exchange."""
    split = adc.n_singles
    overlap = np.vdot(left[:split], right[:split])
    bra = left[split:].reshape(adc.doubles_shape)
    ket = right[split:].reshape(adc.doubles_shape)
    partners = adc.khelper.kconserv[kshift]
    for outer, inner in np.ndindex(bra.shape[:2]):
        partner = partners[inner, outer]
        block = bra[outer, inner]
        exchanged = ket[outer, partner].swapaxes(1, 2)
        overlap += 2 * np.vdot(block, ket[outer, inner])
        overlap -= np.vdot(block, exchanged)
    return overlap


def charged_matvec(adc, kshift, imds=None, eris=None):
    """Bind the IP or EA effective Hamiltonian to a momentum sector.

    Args:
        adc (KRADCIP or KRADCEA): Solver with reference amplitudes.
        kshift (int): Index of the external k point.
        imds (ndarray, optional): Singles matrices over all external k
            points. Built from the supplied integrals if omitted.
        eris (_ChemistsERIs, optional): Transformed MO integrals. Defaults
            to the integrals generated by the solver.

    Returns:
        callable: Takes a flat C-order trial vector with singles followed
        by doubles and returns the Hamiltonian product in the same layout.
        The action includes the charged energy sign and, when applicable,
        the Madelung correction to the doubles block.
    """
    if eris is None:
        eris = adc.ao2mo()
    if imds is None:
        imds = adc.get_imds(eris=eris, kshift=kshift)
    sign = adc._charged_sign
    madelung = None
    if adc.method in ('adc(2)-x', 'adc(3)') and adc.exxdiv is not None:
        madelung = tools.madelung(adc.cell, adc.kpts)
    contract = build_sigma_contraction(
        adc, eris, kshift, imds[kshift], stream=adc._streamed_matrix_terms)
    log = logger.new_logger(adc)

    def apply_hamiltonian(trial):
        start = logger.process_clock(), logger.perf_counter()
        result, doubles, sigma_doubles = contract(trial)
        if madelung is not None:
            sigma_doubles -= sign * madelung * doubles
        if sign < 0:
            np.negative(result, out=result)
        log.timer_debug1('completed sigma vector calculation', *start)
        return result

    return apply_hamiltonian
