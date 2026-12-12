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
# Author: Samragni Banerjee <samragnibanerjee4@gmail.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

"""Sector scheduling and the matrix-free Davidson interface for periodic ADC."""

import numpy as np

from pyscf import lib
from pyscf.lib import logger


def validate_sectors(nkpts, kptlist, guess):
    """Materialize the sector order once and preserve repeated transfers."""
    kptlist = list(range(nkpts) if kptlist is None else kptlist)
    if not kptlist or not all(isinstance(k, (int, np.integer)) and
                              0 <= k < nkpts for k in kptlist):
        raise ValueError('kptlist must contain valid k-point indices.')
    if guess is not None:
        if isinstance(guess, str) or not hasattr(guess, '__len__'):
            raise NotImplementedError('Supply trial vectors as an array.')
        guess = np.asarray(guess)
        if len(guess) != len(kptlist):
            raise ValueError('Expected one set of guesses per sector.')
    return kptlist, guess


def solve_sector(action, diag, initial, *, tol, tol_residual, max_space,
                 max_cycle, max_memory, verbose):
    """Solve a prepared linear problem without accessing ADC or its ERIs."""
    return lib.linalg_helper.davidson_nosym1(
        lambda xs: [action(x) for x in xs], initial, diag,
        nroots=len(initial), tol=tol, tol_residual=tol_residual,
        max_space=max_space, max_cycle=max_cycle, max_memory=max_memory,
        verbose=verbose)


def allocate_results(adc, nsectors, nroots):
    """Allocate results in caller order, including zeroed optional properties."""
    shape = nsectors, nroots
    dtype = np.result_type(adc.t2[0])
    energies = np.empty(shape)
    roots = np.empty((*shape, adc.vector_size()), dtype=dtype)
    converged = np.empty(shape, dtype=bool)
    strengths = np.zeros(shape)
    transitions = np.zeros((nsectors, *adc._transition_shape(nroots)),
                           dtype=dtype)
    return energies, roots, strengths, transitions, converged


def solve_sectors(adc, eris, kptlist, nroots, guess):
    """Prepare each sector once, then store roots and optional properties."""
    log = logger.new_logger(adc)
    energies, roots, strengths, transitions, converged = allocate_results(
        adc, len(kptlist), nroots)
    shared = adc._shared_imds(eris)
    for k, shift in enumerate(kptlist):
        start = logger.process_clock(), logger.perf_counter()
        action, diag = adc.gen_matvec(shift, shared, eris)
        options = {} if guess is None else dict(type_='read', ini=guess[k])
        initial = adc._init_guess(nroots, diag, kshift=shift, **options)
        start = log.timer_debug1('prepare sector %d' % shift, *start)
        conv, values, vectors = solve_sector(
            action, diag, initial, tol=adc.conv_tol,
            tol_residual=adc.tol_residual, max_space=adc.max_space,
            max_cycle=adc.max_cycle, max_memory=adc.max_memory, verbose=log)
        start = log.timer_debug1('Davidson sector %d' % shift, *start)
        energies[k], roots[k], converged[k] = values.real, vectors, conv
        del action, diag, initial, vectors
        columns = adc._prepare_root_vectors(shift, roots[k])
        if adc.compute_properties:
            strengths[k], transitions[k] = adc.get_properties(
                shift, columns, nroots, energies=energies[k])
            log.timer_debug1('properties sector %d' % shift, *start)
        del columns
    return energies, roots, strengths, transitions, converged
