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

"""Spin-independent control flow for periodic ADC calculations.

Reference implementations own their orbitals, amplitudes and integrals.
Each ADC type packs its spin and momentum blocks into flat trial vectors.
The Davidson solver sees only these vectors and the matrix action.
"""

from abc import ABC, abstractmethod
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from pyscf import __config__, lib
from pyscf.lib import logger
from pyscf.lib.parameters import LOOSE_ZERO_TOL
from pyscf.pbc.adc import kadc_logging
from pyscf.pbc.adc.kadc_momentum import get_contract


SUPPORTED_METHODS = frozenset({'adc(2)', 'adc(2)-x', 'adc(3)'})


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


def solve_kpoint(adc, eris, shared, shift, nroots, guess):
    """Prepare one matrix action and calculate its roots and properties.

    Args:
        adc: ADC driver with a prepared ground state.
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
    initial = adc.get_init_guess(nroots, diag, kshift=shift, guess=guess)
    start = log.timer_debug1(f'prepare sector {shift}', *start)
    conv, values, vectors = lib.linalg_helper.davidson_nosym1(
        lambda xs: [action(x) for x in xs], initial, diag,
        nroots=len(initial), tol=adc.conv_tol, tol_residual=adc.tol_residual,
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
    settings = adc._parallel_backend().settings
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


def solve_kpoints(adc, eris, kptlist, nroots, guess):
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
    backend = adc._parallel_backend()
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
            row = solve_kpoint(adc, eris, shared, shift, nroots, initial)
            save_result(path, row)
            for dest, value in zip(results, row):
                dest[i] = value
            del row
    return results


class KADCBase(lib.StreamObject, ABC):
    """Common calculation lifecycle for periodic ADC reference families.

    Implement _compute_reference() and call _init_solver() when creating
    a fresh reference. A reference-only driver can run kernel(0).
    Excitation drivers also define _strength_label, vector_size(),
    gen_matvec(), _result_dtype() and _transition_shape(). Properties
    require get_properties() and the appropriate normalization convention.

    The shared solver only needs flat vectors, a diagonal and a callable
    for each sector. It never infers spin multiplicity from orbital counts.
    """

    _keys = {
        'method', 'nroots', 'nworkers', 'momentum_chunk_size', 'table_format',
        'checkpoint_dir', 'tensor_backend', 'max_space', 'max_cycle',
        'conv_tol', 'tol_residual', 'compute_properties',
        'E', 'U', 'X', 'P', 'converged', 'e_corr', 'cell', 'kpts',
    }
    nroots = 1
    nworkers = None
    tensor_backend = 'numpy'
    table_format = 'aligned'
    momentum_chunk_size = None
    checkpoint_dir = None
    compute_properties = True
    _strength_label = None
    _adc_types = 'an excitation driver'

    def _init_solver(self, config_prefix):
        """Initialize fresh solver controls using a family-specific prefix.

        Args:
            config_prefix (str): PySCF configuration key prefix, including
                the trailing underscore, for example 'adc_kadc_RADC_'.
        """
        self.method = 'adc(2)'
        self.max_space = getattr(__config__, config_prefix + 'max_space', 12)
        self.max_cycle = getattr(__config__, config_prefix + 'max_cycle', 50)
        self.conv_tol = getattr(__config__, config_prefix + 'conv_tol', 1e-7)
        self.tol_residual = getattr(
            __config__, config_prefix + 'tol_res', 1e-4)

    @abstractmethod
    def _compute_reference(self, eris=None):
        """Store amplitudes and e_corr and return the active integral owner."""

    def dump_flags(self, verbose=None):
        """Log the approximation used by a minimal ADC driver."""
        logger.new_logger(self, verbose).info('ADC method = %s', self.method)
        return self

    def _reset_momentum_cache(self):
        """Discard any family-specific cached maps or transition data."""

    def _parallel_backend(self):
        """Return a worker and checkpoint adapter, or None for serial use.

        A new spin layout can use serial Davidson immediately. It must
        provide its own reference serialization before enabling workers.
        """
        return None

    def _shared_imds(self, eris):
        """Return reusable intermediates, if any, for the requested sectors."""
        return None

    def _project_guess(self, vector, kshift):
        """Project a private trial vector onto active configurations in place.

        A compact basis has no padding. Drivers with padded or excluded
        configurations must override this operation for their own layout.
        """

    def _prepare_root_vectors(self, kshift, roots):
        """Return independent property columns for an orthonormal basis.

        Drivers with a nontrivial metric supply their own normalization.
        """
        return roots.T.copy() if self.compute_properties else None

    def kernel(self, nroots=None, guess=None, eris=None, kptlist=None):
        r"""Compute the reference and solve :math:`M(k) U_n=E_n U_n`.

        Args:
            nroots (int, optional): Roots per selected momentum sector, capped
                at vector_size(). None uses self.nroots. A nonpositive value
                requests only the ground-state calculation.
            guess (array_like, optional): Trial vectors with shape
                (len(kptlist), nroots, vector_size()), in kptlist order.
            eris (optional): Pretransformed integrals for this reference.
            kptlist: Momentum-sector indices, defaulting to every k point.

        Returns:
            tuple: E, U, P, X for an excited-state run; these are also stored
                on the driver. E/P have shape (nsectors, nroots), and U has
                shape (nsectors, nroots, vector_size()). For restricted ADC,
                X has shape (nsectors, nmo, nroots) for IP/EA, or
                (nsectors, nroots, nkpts, nmo, nmo) for EE. E is in Hartree.
                P contains spectral factors (IP/EA) or oscillator strengths
                (EE). With properties disabled, P and X are zero arrays.
                A reference-only run returns scalar e_corr in Hartree and
                clears all excitation results.

        Raises:
            TypeError: nroots is not an integer.
            ValueError: A momentum index or trial vector is invalid.
            NotImplementedError: Positive roots require an excitation solver
                and array-like trial vectors.

        Notes:
            Charged sectors share a singles intermediate across all k points.
            EE builds one per momentum transfer and stores metric-normalized
            eigenvectors. Read E, U, P and X from the solver after kernel().

            With nworkers=None the standard IP, EA and EE drivers use the
            PySCF thread count and CPU affinity as upper limits. Small jobs,
            custom actions and jobs with limited memory or scratch run
            serially. Each worker uses one native thread. Use nworkers=1
            to disable sector multiprocessing.

            Drivers without a worker backend run serially. Explicit worker
            counts above one and checkpoints require such a backend.
            Set checkpoint_dir to reuse converged sectors on a later run.
            Each file contains roots and properties in NumPy format. Keep
            enough free space for the eigenvectors. The reference is still
            calculated and compared byte for byte before a restart.

        Examples:
            Create the two-k-point helium reference below; lattice vectors
            are in Angstrom and energies are in Hartree:

            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCEE
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcee = KRADCEE(kmf)
            >>> round(mykradcee.kernel(nroots=0), 8)
            -0.00416766
            >>> excitation_results = mykradcee.kernel(nroots=2, kptlist=[0])
            >>> mykradcee.E.round(6).tolist()
            [[1.756312, 2.102047]]
        """
        if nroots is None:
            nroots = self.nroots
        if not isinstance(nroots, (int, np.integer)):
            raise TypeError('nroots must be an integer.')
        if nroots > 0 and self._strength_label is None:
            raise NotImplementedError(
                f'Choose {self._adc_types} for excitation calculations.')
        # Rebuild reference data shared by all requested momentum sectors.
        self._reset_momentum_cache()
        start = logger.process_clock(), logger.perf_counter()
        self.dump_flags()
        eris = self._compute_reference(eris)
        logger.timer_debug1(self, 'ADC reference', *start)
        if nroots < 1:
            self._set_results()
            return self.e_corr

        started = logger.process_clock(), logger.perf_counter()
        log = logger.Logger(self.stdout, self.verbose)
        nroots = min(nroots, self.vector_size())
        kptlist, guess = validate_sectors(self.nkpts, kptlist, guess)
        results = solve_kpoints(self, eris, kptlist, nroots, guess)
        # Publish only after all requested momenta have been solved.
        self._set_results(kptlist, results)
        n_unconverged = self.converged.size - np.count_nonzero(self.converged)
        if n_unconverged:
            log.warn('Davidson failed to converge for %d root(s).',
                     n_unconverged)
        if self.verbose >= logger.INFO:
            kadc_logging.log_roots(self)
        log.timer('ADC', *started)
        return self.E, self.U, self.P, self.X

    def irreducible_sectors(self, space_group=False, time_reversal=True):
        """Return representatives, full-to-reduced indices and IBZ weights.

        Use kernel(kptlist=representatives) only when the reference and
        active space respect the requested symmetries. Expand scalar energies
        with E[indices]. Eigenvectors and transition properties may require
        additional transformations.
        """
        from pyscf.pbc.lib.kpts import make_kpts
        mesh = make_kpts(self.cell, self.kpts,
                         space_group_symmetry=space_group,
                         time_reversal_symmetry=time_reversal)
        return mesh.ibz2bz, mesh.bz2ibz, mesh.weights_ibz

    def _set_results(self, kptlist=None, results=None):
        """Store roots in request order, or clear them for a reference run."""
        self._kptlist = kptlist
        if results is None:
            self.E = self.U = self.P = self.X = self.converged = None
        else:
            self.E, self.U, self.P, self.X, self.converged = results

    @property
    def nkpts(self):
        """Number of k points in the reference mesh."""
        return len(self.kpts)

    def get_init_guess(self, nroots=None, diag=None, ascending=True,
                        *, guess=None, kshift=0):
        r"""Build Davidson unit guesses or validate supplied root vectors.

        Args:
            nroots (int): Number of guesses, from 1 to vector_size().
            diag (ndarray, optional): Preconditioner of length vector_size().
                With None, obtain it from get_diag(kshift).
            ascending (bool): Choose the lowest diagonal entries first;
                False chooses the highest. Ignored for supplied vectors.
            guess (array_like, optional): Trial vectors with shape
                (nroots, vector_size()). None selects unit vectors.
                A copy is made and frozen/padded components are zeroed.
            kshift (int, optional): Momentum sector, defaulting to zero.

        Returns:
            list[ndarray]: nroots vectors of length vector_size(). Invalid
            input shapes and zero-norm guesses raise ValueError.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = KRADCIP(kmf)
            >>> guesses = mykradcip.get_init_guess(2, diag=np.arange(5.0))
            >>> [int(np.argmax(vector)) for vector in guesses]
            [0, 1]
        """
        if nroots is None:
            nroots = self.nroots
        dim = self.vector_size()
        if not 1 <= nroots <= dim:
            raise ValueError('nroots must be between 1 and vector_size().')
        # Project supplied trial vectors onto the active orbital space.
        if guess is not None:
            guesses = np.asarray(guess).T.copy()
            if guesses.shape != (dim, nroots):
                raise ValueError(
                    f'Expected trial vectors of shape ({nroots}, {dim}).')
            for root in range(nroots):
                self._project_guess(guesses[:, root], kshift)
        else:
            # Seed Davidson with unit vectors at the selected diagonal entries.
            if diag is None:
                diag = self.get_diag(kshift)
            order = np.argsort(diag)
            if not ascending:
                order = order[::-1]
            guesses = np.zeros((dim, nroots), dtype=diag.dtype)
            guesses[order[:nroots], np.arange(nroots)] = 1
        for root in range(nroots):
            if np.linalg.norm(guesses[:, root]) < LOOSE_ZERO_TOL:
                raise ValueError(f'Guess vector {root} has zero norm; '
                                 'check frozen orbitals and the input.')
        return [guesses[:, root] for root in range(nroots)]

    def __setattr__(self, name, value):
        r"""Validate solver settings and normalize the method name.

        Args:
            name (str): Attribute name.
            value: New value.

        Raises:
            AttributeError: type_ or method_type is supplied. Construct
                a concrete driver to select the ADC type.
        """
        if name == 'method':
            if not isinstance(value, str):
                raise TypeError('ADC method must be a string.')
            value = value.lower()
            if value not in SUPPORTED_METHODS:
                raise NotImplementedError(
                    f'Unsupported ADC approximation {value!r}')
        if name == 'table_format' and value not in ('aligned', 'csv'):
            raise ValueError("table_format must be 'aligned' or 'csv'.")
        if name == 'tensor_backend':
            get_contract(value)
        if name == 'momentum_chunk_size' and value is not None:
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('momentum_chunk_size must be positive.')
        if name in ('type_', 'method_type'):
            raise AttributeError(
                f'Select an ADC type with {self._adc_types}.')
        super().__setattr__(name, value)
