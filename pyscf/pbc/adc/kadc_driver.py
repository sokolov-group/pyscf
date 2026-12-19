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
from contextlib import nullcontext
import csv
import hashlib
from io import StringIO
from itertools import zip_longest
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from pyscf import __config__, lib
from pyscf.data.nist import HARTREE2EV
from pyscf.lib import logger
from pyscf.lib.parameters import LOOSE_ZERO_TOL


DEFAULT_WIDTH = getattr(__config__, 'pbc_adc_line_width', 79)
SUPPORTED_METHODS = frozenset({'adc(2)', 'adc(2)-x', 'adc(3)'})


def kernel(adc, nroots=None, guess=None, eris=None, kptlist=None):
    """Run the ADC reference and requested momentum sectors.

    Return E, U, P and X in kptlist order. A nonpositive root count
    clears the excitation results and returns e_corr. Energies are
    in Hartree. Set nworkers=1 for serial execution.
    """
    if nroots is None:
        nroots = adc.nroots
    if not isinstance(nroots, (int, np.integer)):
        raise TypeError('nroots must be an integer.')
    if nroots > 0 and adc._strength_label is None:
        raise NotImplementedError(
            f'Choose {adc._adc_types} for excitation calculations.')

    # Prepare orbitals, amplitudes and correlation energy once.
    adc._thread_counts = {}
    adc._reset_momentum_cache()
    start = logger.process_clock(), logger.perf_counter()
    adc.dump_flags()
    eris = adc._compute_amplitudes_and_energy(eris)
    logger.timer_debug1(adc, 'ADC reference', *start)
    if nroots < 1:
        adc._kptlist = None
        adc.E = adc.U = adc.P = adc.X = adc.converged = None
        return adc.e_corr

    # Solve the requested momenta, preserving the order of kptlist.
    started = logger.process_clock(), logger.perf_counter()
    log = logger.Logger(adc.stdout, adc.verbose)
    nroots = min(nroots, adc.vector_size())
    kptlist, guess = validate_kpoints(adc.nkpts, kptlist, guess)
    # Publish only after all requested momenta have been solved.
    adc.E, adc.U, adc.P, adc.X, adc.converged = solve_kpoints(
        adc, eris, kptlist, nroots, guess)
    adc._kptlist = kptlist
    n_unconverged = adc.converged.size - np.count_nonzero(adc.converged)
    if n_unconverged:
        log.warn('Davidson failed to converge for %d root(s).',
                 n_unconverged)
    if adc.verbose >= logger.INFO:
        _log_roots(adc)
    log.timer('ADC', *started)
    return adc.E, adc.U, adc.P, adc.X


def solve_kpoints(adc, eris, kptlist, nroots, guess):
    """Reuse reference intermediates across pending momentum sectors."""
    backend = adc._parallel_backend
    if backend is None and (adc.checkpoint_dir is not None or
                            adc.nworkers not in (None, 1)):
        raise NotImplementedError(
            'This reference needs a sector backend for checkpoints or '
            'multiple workers.')
    results = allocate_results(adc, len(kptlist), nroots)
    arrays = None
    if backend is not None:
        arrays = backend.reference_arrays(adc, eris, guess)
    jobs = _pending_kpoints(adc, arrays, kptlist, nroots, results)
    if not jobs:
        return results
    shared = adc.get_shared_imds(eris)
    workers = 1
    if backend is not None:
        arrays = backend.worker_arrays(adc, arrays, shared)
        workers = backend.worker_count(adc, jobs, nroots, arrays)
    logger.info(adc, 'ADC sector workers = %d', workers)
    if workers > 1:
        backend.solve(adc, arrays, jobs, nroots=nroots, workers=workers,
                      results=results)
    else:
        for i, shift, path in jobs:
            initial = None if guess is None else guess[i]
            row = solve_kpoint(adc, eris, shared, shift, nroots, initial)
            save_result(path, row)
            for dest, value in zip(results, row):
                dest[i] = value
            del row
    return results


def solve_kpoint(adc, eris, shared, shift, nroots, guess):
    """Build the ADC action, solve for roots and compute their properties.

    See Banerjee and Sokolov (2019), Sec. III A,
    DOI 10.1063/1.5131771, for the conventional charged ADC algorithm.
    """
    log = logger.new_logger(adc)
    start = logger.process_clock(), logger.perf_counter()
    # 1. Prepare the ADC matrix action and preconditioner.
    apply_matrix, diagonal = adc.gen_matvec(shift, shared, eris)
    initial = adc.get_init_guess(nroots, diagonal, kshift=shift, guess=guess)
    start = log.timer_debug1(f'prepare sector {shift}', *start)

    # 2. Apply the effective Hamiltonian to each Davidson trial vector.
    def matvec(trials):
        return [apply_matrix(trial) for trial in trials]

    ops = nullcontext({})
    if getattr(adc, '_parallel_davidson', False):
        ops = adc._parallel_backend.davidson_ops(adc, diagonal.size)
    with ops as options:
        solve = lib.linalg_helper.davidson_nosym1
        root_status, eigenvalues, vectors = solve(
            matvec, initial, diagonal, nroots=len(initial),
            tol=adc.conv_tol, tol_residual=adc.tol_residual,
            max_space=adc.max_space, max_cycle=adc.max_cycle,
            max_memory=adc.max_memory, verbose=log, **options)
    start = log.timer_debug1(f'Davidson sector {shift}', *start)
    # Release the contraction cache before computing transition properties.
    apply_matrix = None
    del matvec, diagonal, initial
    row = tuple(x[0] for x in allocate_results(adc, 1, nroots))
    energies, roots, strengths, transitions, converged = row
    energies[:], roots[:], converged[:] = (
        eigenvalues.real, vectors, root_status)
    del vectors

    # 3. Normalize the roots and evaluate the requested properties.
    # EE normalizes saved roots even when properties are disabled.
    columns = adc._root_columns(shift, roots)
    if adc.compute_properties:
        strengths[:], transitions[:] = adc.get_properties(
            shift, columns, nroots, energies=energies)
        log.timer_debug1(f'properties sector {shift}', *start)
    return row


def get_init_guess(adc, nroots=None, diag=None, ascending=True,
                   *, guess=None, kshift=0):
    """Project supplied Davidson guesses or seed from the diagonal.

    Supply a row per root with vector_size() entries. By default, unit
    vectors are selected from the lowest preconditioner entries.
    """
    if nroots is None:
        nroots = adc.nroots
    dim = adc.vector_size()
    if not 1 <= nroots <= dim:
        raise ValueError('nroots must be between 1 and vector_size().')
    # Project supplied trial vectors onto the active orbital space.
    if guess is not None:
        guesses = np.asarray(guess).T.copy()
        if guesses.shape != (dim, nroots):
            raise ValueError(
                f'Expected trial vectors of shape ({nroots}, {dim}).')
        for root in range(nroots):
            adc._project_guess(guesses[:, root], kshift)
    else:
        # Seed Davidson with unit vectors at the selected diagonal entries.
        if diag is None:
            diag = adc.get_diag(kshift)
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


def validate_kpoints(nkpts, kptlist, guess):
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
    dtype = adc._result_dtype
    energies = np.empty(shape)
    roots = np.empty((*shape, adc.vector_size()), dtype=dtype)
    converged = np.empty(shape, dtype=bool)
    strengths = np.zeros(shape)
    transitions = np.zeros((nsectors, *adc._transition_shape(nroots)),
                           dtype=dtype)
    return energies, roots, strengths, transitions, converged


# Checkpoint storage and restart
def _checkpoint_folder(adc, arrays, nroots):
    """Fingerprint the active reference, settings and integral contents.

    Returns:
        Path or None: Directory keyed by the cell, orbitals, amplitudes,
        integrals, guesses and numerical options. A local callback gives
        no checkpoint directory. Hashing by leading slice bounds the extra
        memory required for disk-backed data.
    """
    settings = adc._parallel_backend.settings(adc)
    if settings is None:
        logger.info(adc, 'Skipping ADC checkpoints for a local tensor backend')
        return None
    cell = adc.cell
    # Version 3 identifies the callable contraction backend.
    metadata = [3, type(adc).__name__, settings, nroots, adc.frozen,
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


def _pending_kpoints(adc, arrays, shifts, nroots, results):
    """Restore compatible rows and list the sectors still requiring work.

    Returns:
        list: Tuples of output position, mesh index and optional path.
        Incomplete or incompatible archives are recomputed.
    """
    folder = None
    if adc.checkpoint_dir is not None:
        folder = _checkpoint_folder(adc, arrays, nroots)
    if folder is None:
        return [(i, k, None) for i, k in enumerate(shifts)]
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


class KADCBase(lib.StreamObject, ABC):
    """Common calculation lifecycle for periodic ADC reference families.

    Implement _compute_amplitudes_and_energy() for the reference family.
    Call _init_solver_settings() when constructing a fresh reference.
    Excitation drivers also define _strength_label, vector_size(),
    gen_matvec(), _result_dtype and _transition_shape(). Properties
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
    table_format = 'aligned'
    momentum_chunk_size = None
    checkpoint_dir = None
    compute_properties = True
    _strength_label = None
    _adc_types = 'an excitation driver'
    _parallel_backend = None

    kernel = kernel
    get_init_guess = get_init_guess

    def _init_solver_settings(self, config_prefix):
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
    def _compute_amplitudes_and_energy(self, eris=None):
        """Store amplitudes and e_corr and return the active integral owner."""

    def dump_flags(self, verbose=None):
        """Log the approximation used by a minimal ADC driver."""
        logger.new_logger(self, verbose).info('ADC method = %s', self.method)
        return self

    @property
    def nkpts(self):
        """Number of k points in the reference mesh."""
        return len(self.kpts)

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

    def _reset_momentum_cache(self):
        """Discard any family-specific cached maps or transition data."""

    def get_shared_imds(self, eris):
        """Return reusable intermediates, if any, for the requested sectors."""
        return None

    def _project_guess(self, vector, kshift):
        """Project a private trial vector onto active configurations in place.

        A compact basis has no padding. Drivers with padded or excluded
        configurations must override this operation for their own layout.
        """

    def _root_columns(self, kshift, roots):
        """Return independent property columns for an orthonormal basis.

        Drivers with a nontrivial metric supply their own normalization.
        """
        return roots.T.copy() if self.compute_properties else None

    def __setattr__(self, name, value):
        r"""Validate solver settings and normalize the method name.

        Args:
            name (str): Attribute name.
            value: New value.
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
        if name == 'tensor_backend' and not callable(value):
            raise TypeError('tensor_backend must be a callable.')
        if name == 'momentum_chunk_size' and value is not None:
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('momentum_chunk_size must be positive.')
        super().__setattr__(name, value)


# Calculation reporting


def table_lines(data, title=None, width=None, *, table_format='aligned'):
    r"""Format columns as a comma-separated table, without writing to stdout.

    Args:
        data (dict): Ordered column headings and sequences of formatted cells.
        title (str, optional): Heading; the footer reads ``End of <title>``.
        width (int, optional): Minimum width of the aligned table.
        table_format (str): 'aligned' for human-readable columns or 'csv'
            for quoted CSV records without titles, padding or footers.

    Returns:
        list[str]: Printable lines. Short columns are padded with empty cells.

    Examples:
        Format and print every line of a fixed-width two-column table:

        >>> from pyscf.pbc.adc.kadc_driver import table_lines
        >>> lines = table_lines(
        ...     {'k': [0, 1], 'Energy': ['1.0', '2.0']}, title='ADC', width=24)
        >>> for line in lines:  # doctest: +NORMALIZE_WHITESPACE
        ...     print(line)
        **********ADC***********
            k    ,    Energy
            0    ,      1.0
            1    ,      2.0
        *******End of ADC*******
        >>> [[cell.strip() for cell in row.split(',')] for row in lines[1:-1]]
        [['k', 'Energy'], ['0', '1.0'], ['1', '2.0']]
        >>> all(len(line) == 24 for line in lines)
        True
        >>> table_lines({})
        []

        A missing cell is left empty; width is a minimum and grows when
        the headings or formatted values need more space:

        >>> from pyscf.pbc.adc.kadc_driver import table_lines
        >>> rows = table_lines({'k': [0, 1], 'E': ['1.0']}, width=5)
        >>> [cell.strip() for cell in rows[-1].split(',')]
        ['1', '']
    """
    if table_format not in ('aligned', 'csv'):
        raise ValueError("table_format must be 'aligned' or 'csv'.")
    if not data:
        return []
    columns = [[str(x) for x in values] for values in data.values()]
    headings = [str(x) for x in data]
    rows = zip_longest(*columns, fillvalue='')
    if table_format == 'csv':
        output = StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow(headings)
        writer.writerows(rows)
        return output.getvalue().splitlines()

    # Spread unused table width evenly after sizing columns to their contents.
    widths = [max(map(len, [heading, *column]))
              for heading, column in zip(headings, columns)]
    line_width = max(
        DEFAULT_WIDTH if width is None else width,
        len(f'End of {title}') if title else 0,
        sum(widths) + 2 * (len(widths) - 1))
    padding = line_width - sum(widths) - 2 * (len(widths) - 1)
    extra, remainder = divmod(padding, len(widths))
    widths = [size + extra + (i < remainder) for i, size in enumerate(widths)]

    def row(values):
        r"""Center one row within the column widths captured by table_lines().

        Args:
            values (sequence[str]): Formatted cells, one per captured column
                width.

        Returns:
            str: Comma-space-separated row. Each cell is centered and padded to
            its assigned width; this helper performs no numeric conversion.
        """
        return ', '.join(
            f'{value:^{size}}' for value, size in zip(values, widths))

    lines = [f'{title:*^{line_width}}'] if title else []
    lines.append(row(headings))
    lines.extend(row(values) for values in rows)
    if title:
        lines.append(f"{'End of ' + title:*^{line_width}}")
    return lines


def log_table(adc, data, title=None, *, width=None):
    r"""Write a formatted ADC table through the PySCF INFO logger.

    Args:
        adc: Object supplying stdout and verbose to the PySCF logger.
        data (dict): Ordered headings and formatted cell sequences, as in
            table_lines(). Unequal column lengths are padded with empty cells.
        title (str, optional): Centered title and matching End of <title>
            footer.
        width (int, optional): Minimum aligned output width.

    Returns:
        None: Emit records at INFO level in the selected table format.

    Examples:
        >>> import io
        >>> from pyscf.lib import logger
        >>> from pyscf.pbc.adc.kadc_driver import log_table
        >>> from types import SimpleNamespace
        >>> output = io.StringIO()
        >>> model = SimpleNamespace(stdout=output, verbose=logger.INFO)
        >>> log_table(model, {'k': [0], 'E': ['1.0']}, 'ADC')
        >>> 'End of ADC' in output.getvalue()
        True
    """
    if adc.verbose < logger.INFO:
        return
    style = getattr(adc, 'table_format', 'aligned')
    for line in table_lines(data, title, width, table_format=style):
        logger.info(adc, '%s', line)


def _log_roots(adc):
    """Log a row per root and sector, preserving repeated sectors."""
    table = {'Method': [], 'k': [], 'Root': [], 'Energy (Eh)': [],
             'Energy (eV)': []}
    if adc.compute_properties:
        table[adc._strength_label] = []
    table['Converged'] = []
    for position, shift in enumerate(adc._kptlist):
        for root, energy in enumerate(adc.E[position]):
            table['Method'].append(adc.method)
            table['k'].append(shift)
            table['Root'].append(root)
            table['Energy (Eh)'].append(f'{energy:.10f}')
            table['Energy (eV)'].append(f'{energy * HARTREE2EV:.8f}')
            if adc.compute_properties:
                strength = adc.P[position, root]
                table[adc._strength_label].append(f'{strength:.8f}')
            table['Converged'].append(adc.converged[position, root])
    log_table(adc, table, 'ADC calculation summary')
