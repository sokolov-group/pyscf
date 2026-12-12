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

"""Sector scheduling and matrix-free Davidson for periodic ADC."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from pyscf import lib
from pyscf.lib import logger


def validate_sectors(nkpts, kptlist, guess):
    """Materialize the sector order once and preserve repeated transfers.

    Args:
        nkpts (int): Size of the full mesh.
        kptlist (iterable or None): Requested indices in output order.
        guess (array_like or None): One set of vectors per list entry.

    Returns:
        tuple: List of mesh indices and an array of guesses or None.
        A repeated index may have a distinct guess at each position.
    """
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
    """Solve a prepared linear problem without accessing ADC or its ERIs.

    Args:
        action (callable): Map one flat trial vector to its sigma vector.
        diag (ndarray): Approximate diagonal in the same packed basis.
        initial (sequence): One starting vector per requested root.
        tol, tol_residual (float): Energy and residual convergence criteria.
        max_space, max_cycle (int): Subspace and iteration limits.
        max_memory (float): Davidson memory allowance in MB.
        verbose: PySCF logger or verbosity level.

    Returns:
        tuple: Convergence flags, eigenvalues in Hartree and root vectors.
        The sector driver applies the appropriate normalization afterwards.
    """
    return lib.linalg_helper.davidson_nosym1(
        lambda xs: [action(x) for x in xs], initial, diag,
        nroots=len(initial), tol=tol, tol_residual=tol_residual,
        max_space=max_space, max_cycle=max_cycle, max_memory=max_memory,
        verbose=verbose)


def allocate_results(adc, nsectors, nroots):
    """Allocate ordered results with zeroed optional properties.

    Returns:
        tuple: Energies, vectors, strengths, transition quantities and flags.
        The first two axes of the energies are sector position and root.
        Charged transitions use (sector, orbital, root), whereas EE densities
        use (sector, root, k, orbital, orbital).
    """
    shape = nsectors, nroots
    dtype = adc._result_dtype()
    energies = np.empty(shape)
    roots = np.empty((*shape, adc.vector_size()), dtype=dtype)
    converged = np.empty(shape, dtype=bool)
    strengths = np.zeros(shape)
    transitions = np.zeros((nsectors, *adc._transition_shape(nroots)),
                           dtype=dtype)
    return energies, roots, strengths, transitions, converged


def solve_one(adc, eris, shared, shift, nroots, guess):
    """Prepare one matrix action and calculate its roots and properties.

    Args:
        adc: Sector driver with a prepared ground state.
        eris: Active integral container.
        shared: Charged singles matrix for all momenta, a pair of EE
            one-body corrections or None.
        shift (int): Physical mesh index, independent of result position.
        nroots (int): Number of eigenpairs.
        guess (ndarray or None): Initial vectors for this sector only.

    Returns:
        tuple: One row of the arrays described by allocate_results().
        The Hamiltonian action is prepared once and reused by Davidson.
    """
    log = logger.new_logger(adc)
    start = logger.process_clock(), logger.perf_counter()
    action, diag = adc.gen_matvec(shift, shared, eris)
    options = {} if guess is None else dict(type_='read', ini=guess)
    initial = adc._init_guess(nroots, diag, kshift=shift, **options)
    start = log.timer_debug1(f'prepare sector {shift}', *start)
    conv, values, vectors = solve_sector(
        action, diag, initial, tol=adc.conv_tol, tol_residual=adc.tol_residual,
        max_space=adc.max_space, max_cycle=adc.max_cycle,
        max_memory=adc.max_memory, verbose=log)
    start = log.timer_debug1(f'Davidson sector {shift}', *start)
    del action, diag, initial
    row = tuple(x[0] for x in allocate_results(adc, 1, nroots))
    energies, roots, strengths, transitions, converged = row
    energies[:], roots[:], converged[:] = values.real, vectors, conv
    del vectors
    columns = adc._prepare_root_vectors(shift, roots)
    if adc.compute_properties:
        strengths[:], transitions[:] = adc.get_properties(
            shift, columns, nroots, energies=energies)
        log.timer_debug1(f'properties sector {shift}', *start)
    return row


def _checkpoint_folder(adc, arrays, nroots):
    """Fingerprint the active reference, settings and integral contents.

    Returns:
        Path: Directory keyed by the cell, orbitals, amplitudes, integrals,
        guesses and numerical options. Hashing by leading slice bounds the
        extra memory required for disk-backed data.
    """
    settings = adc._sector_backend().settings
    cell = adc.cell
    # Version 2 stores phase-covariant charged poles and their root basis.
    metadata = [2, type(adc).__name__, settings(adc), nroots, adc.frozen,
                cell.dimension, cell.cart, cell.precision]
    header = json.dumps(
        metadata, sort_keys=True, default=lambda x: x.tolist())
    digest = hashlib.sha256(header.encode())
    data = dict(arrays, lattice=cell.lattice_vectors(), atoms=cell._atm,
                basis=cell._bas, environment=cell._env, mesh=cell.mesh)
    for key, x in sorted(data.items()):
        digest.update(str((key, x.shape, x.dtype)).encode())
        for block in x:
            digest.update(np.ascontiguousarray(block).view(np.uint8))
    folder = Path(adc.checkpoint_dir).expanduser() / digest.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_result(path, row):
    """Publish complete, converged rows atomically, including properties.

    An unset path disables checkpointing. All roots must converge before
    a temporary file replaces the destination in the same directory.
    """
    if path is None or not row[-1].all():
        return
    with tempfile.NamedTemporaryFile(dir=Path(path).parent,
                                     delete=False) as tmp:
        try:
            np.savez(tmp, *row)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def read_result(path, results, i):
    """Load an unpickled row with the expected shapes and dtypes.

    Args:
        path: NumPy archive produced by the worker or checkpoint writer.
        results (tuple): Preallocated output arrays, modified in place.
        i (int): Position in the requested list, not the physical k index.
    """
    with np.load(path, allow_pickle=False) as archive:
        for j, dest in enumerate(results):
            array = archive[f'arr_{j}']
            if array.shape != dest[i].shape or array.dtype != dest.dtype:
                raise ValueError('Incompatible ADC result')
            dest[i] = array


def _pending(adc, arrays, shifts, nroots, results):
    """Restore compatible rows and list the sectors still requiring work.

    Returns:
        list: Tuples of output position, mesh index and optional path.
        Incomplete or incompatible archives are recomputed.
    """
    if adc.checkpoint_dir is None:
        return [(i, k, None) for i, k in enumerate(shifts)]
    folder = _checkpoint_folder(adc, arrays, nroots)
    jobs = []
    for i, shift in enumerate(shifts):
        path = folder / f'{i}-{shift}.npz'
        try:
            read_result(path, results, i)
            if results[-1][i].all():
                logger.info(adc, 'Restored ADC sector %d', shift)
                continue
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            pass
        jobs.append((i, shift, str(path)))
    return jobs


def solve_sectors(adc, eris, kptlist, nroots, guess):
    """Share reference intermediates across serial or concurrent jobs.

    Args:
        adc: Driver with amplitudes already evaluated.
        eris: Integral owner for the active orbital space.
        kptlist (list): Validated mesh indices, including repeats.
        nroots (int): Roots per sector.
        guess (ndarray or None): Initial vectors in request order.

    Returns:
        tuple: Arrays from allocate_results() in request order. Restored
        sectors bypass both Hamiltonian preparation and diagonalization.
        Only pending sectors enter the worker-count estimate.
    """
    backend = adc._sector_backend()
    if backend is None and (adc.checkpoint_dir is not None or
                            adc.nworkers not in (None, 1)):
        raise NotImplementedError(
            'This reference needs a sector backend for checkpoints or '
            'multiple workers.')
    results = allocate_results(adc, len(kptlist), nroots)
    arrays = None
    if backend is not None:
        arrays = backend.reference_arrays(adc, eris, guess)
    jobs = _pending(adc, arrays, kptlist, nroots, results)
    if not jobs:
        return results
    shared = adc._shared_imds(eris)
    workers = 1
    if backend is not None:
        arrays = backend.worker_arrays(adc, arrays, shared)
        workers = backend.worker_count(adc, jobs, nroots, guess, arrays)
    logger.info(adc, 'ADC sector workers = %d', workers)
    if workers > 1:
        backend.solve(adc, arrays, jobs, nroots, workers, results)
    else:
        for i, shift, path in jobs:
            initial = None if guess is None else guess[i]
            row = solve_one(adc, eris, shared, shift, nroots, initial)
            save_result(path, row)
            for dest, value in zip(results, row):
                dest[i] = value
            del row
    return results
