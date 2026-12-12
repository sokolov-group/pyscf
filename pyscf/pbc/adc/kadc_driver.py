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
A sector provides a flat trial-vector interface to the Davidson solver.
Only that sector needs to know how spin and momentum blocks are packed.
"""

from abc import ABC, abstractmethod

import numpy as np

from pyscf import __config__, lib
from pyscf.lib import logger
from pyscf.lib.parameters import LOOSE_ZERO_TOL
from pyscf.pbc.adc import kadc_solver
from pyscf.pbc.adc.kadc_logging import log_roots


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
        'E', 'T', 'U', 'X', 'P', 'converged', 'e_corr', 'cell', 'kpts',
    }
    nroots = 1
    nworkers = None
    tensor_backend = 'numpy'
    table_format = 'aligned'
    momentum_chunk_size = None
    checkpoint_dir = None
    compute_properties = True
    _strength_label = None
    _sector_choices = 'an excitation driver'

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
        """Log the approximation used by a minimal sector driver."""
        logger.new_logger(self, verbose).info('ADC method = %s', self.method)
        return self

    def _reset_sector_cache(self):
        """Discard any family-specific cached maps or transition data."""

    def _sector_backend(self):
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

            Drivers without a sector backend run serially. Explicit worker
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
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEE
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
                f'Choose {self._sector_choices} for excitation calculations.')
        # Rebuild reference data shared by all requested momentum sectors.
        self._reset_sector_cache()
        start = logger.process_clock(), logger.perf_counter()
        eris = self._compute_reference(eris)
        logger.timer_debug1(self, 'ADC reference', *start)
        if nroots < 1:
            self._clear_excitations()
            return self.e_corr

        started = logger.process_clock(), logger.perf_counter()
        log = logger.Logger(self.stdout, self.verbose)
        self.dump_flags()
        nroots = min(nroots, self.vector_size())
        kptlist, guess = kadc_solver.validate_sectors(
            self.nkpts, kptlist, guess)
        evals, evecs, P, X, conv = self._solve_sectors(
            eris, kptlist, nroots, guess)

        # Publish results only after all selected sectors have been solved.
        self._kptlist = kptlist
        self.E, self.U, self.P, self.converged = evals, evecs, P, conv
        self._save_transitions(X)
        nfalse = conv.size - np.count_nonzero(conv)
        if nfalse:
            log.warn('Davidson iterations for %d root(s) did not converge.',
                     nfalse)
        if self.verbose >= logger.INFO:
            self._log_roots()
        log.timer('ADC', *started)
        return evals, evecs, P, X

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

    def _solve_sectors(self, eris, kptlist, nroots, guess):
        """Solve the requested sectors in order, reusing shared IMDS."""
        return kadc_solver.solve_sectors(self, eris, kptlist, nroots, guess)

    def _save_transitions(self, X):
        """Keep the complete set of transition arrays in kptlist order."""
        self.X = X

    _log_roots = log_roots

    def _clear_excitations(self):
        r"""Clear saved excited-state data after a reference-only calculation.

        Returns:
            None: Set E, U, P, X, T, converged and _adc_es to None.
            Ground-state amplitudes, energy and orbitals remain available.
        """
        self.E = self.U = self.P = self.X = self.T = None
        self.converged = None
        self._adc_es = None
        self._kptlist = None

    @property
    def nkpts(self):
        r"""Return the number of k points in the current reference mesh.

        Returns:
            int: len(kpts). This property reflects a changed mesh immediately;
            cached orbital and momentum data still need invalidation after
            changes.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> mykradcbase.nkpts
            2
        """
        return len(self.kpts)

    def _init_guess(self, nroots=None, diag=None, ascending=True,
                    type_=None, ini=None, kshift=None):
        r"""Build sector unit guesses or validate supplied root vectors.

        Args:
            nroots (int): Number of guesses, from 1 to vector_size().
            diag (ndarray, optional): Preconditioner of length vector_size().
                With None, obtain it from get_diag(kshift).
            ascending (bool): Choose the lowest diagonal entries first;
                False chooses the highest. Ignored for supplied vectors.
            type_ (str, optional): None selects unit guesses; 'read' selects
                ini. Other values are unsupported.
            ini (array_like, optional): Input of shape (nroots, vector_size()).
                A copy is made and frozen/padded components are zeroed.
            kshift (int, optional): Momentum sector, defaulting to zero.

        Returns:
            list[ndarray]: nroots vectors of length vector_size(). Invalid
            input shapes and zero-norm guesses raise ValueError.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = KRADCIP(kmf)
            >>> guesses = mykradcip._init_guess(2, diag=np.arange(5.0))
            >>> [int(np.argmax(vector)) for vector in guesses]
            [0, 1]
        """
        if nroots is None:
            nroots = self.nroots
        if type_ not in (None, 'read'):
            raise NotImplementedError(f'Unknown initial-guess type: {type_!r}')
        dim = self.vector_size()
        if not 1 <= nroots <= dim:
            raise ValueError('nroots must be between 1 and vector_size().')
        # Project supplied trial vectors onto the active orbital space.
        if type_ == 'read':
            g = np.asarray(ini).T.copy()
            if g.shape != (dim, nroots):
                raise ValueError(
                    f'Expected trial vectors of shape ({nroots}, {dim}).')
            shift = 0 if kshift is None else kshift
            for root in range(nroots):
                self._project_guess(g[:, root], shift)
        else:
            # Seed Davidson with unit vectors at the selected diagonal entries.
            if diag is None:
                diag = self.get_diag(0 if kshift is None else kshift)
            order = np.argsort(diag)
            if not ascending:
                order = order[::-1]
            g = np.zeros((dim, nroots), dtype=diag.dtype)
            g[order[:nroots], np.arange(nroots)] = 1
        for root in range(nroots):
            if np.linalg.norm(g[:, root]) < LOOSE_ZERO_TOL:
                raise ValueError(f'Guess vector {root} has zero norm; '
                                 'check frozen orbitals and the input.')
        return [g[:, root] for root in range(nroots)]

    def __setattr__(self, name, value):
        r"""Assign an attribute, rejecting the removed sector-string settings.

        Args:
            name (str): Attribute name.
            value: New value.

        Raises:
            AttributeError: type_ or method_type is supplied. Construct
                a concrete driver to select the excitation sector.
        """
        if name == 'table_format' and value not in ('aligned', 'csv'):
            raise ValueError("table_format must be 'aligned' or 'csv'.")
        if name == 'tensor_backend':
            from pyscf.pbc.adc.kadc_tensor import get_contract
            get_contract(value)
        if name == 'momentum_chunk_size' and value is not None:
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('momentum_chunk_size must be positive.')
        if name in ('type_', 'method_type'):
            raise AttributeError(
                f'Select a sector with {self._sector_choices}.')
        super().__setattr__(name, value)
