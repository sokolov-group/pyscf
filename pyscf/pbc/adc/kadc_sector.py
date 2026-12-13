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

"""Shared layout and solver interface for restricted excitation sectors."""

from abc import abstractmethod

import numpy as np

from pyscf.lib.parameters import LOOSE_ZERO_TOL
from pyscf.pbc.adc.kadc_base import KRADCBase


class _KRADCSector(KRADCBase):
    """Use two packed blocks with sector-specific dimensions and metric.

    A sector supplies the singles and doubles shapes in C order, its
    matrix action, and the property calculation. The reference alone
    needs none of these excitation-specific operations.
    """

    @property
    @abstractmethod
    def singles_shape(self):
        """Return the singles axes, including independent momenta."""

    @property
    @abstractmethod
    def doubles_shape(self):
        """Return the doubles axes, including independent momenta."""

    @property
    def n_singles(self):
        r"""Return the number of entries in the sector singles block.

        Returns:
            int: Product of singles_shape, including active-space padding.

        Examples:
            The singles part of a trial vector is
            ``vector[:solver.n_singles]``.
        """
        return int(np.prod(self.singles_shape))

    @property
    def n_doubles(self):
        r"""Return the number of entries in the sector doubles block.

        Returns:
            int: Product of doubles_shape, including active-space padding.

        Examples:
            Allocate a flat doubles vector with ``np.zeros(solver.n_doubles)``.
        """
        return int(np.prod(self.doubles_shape))

    def vector_size(self):
        r"""Return the flattened singles-plus-doubles excitation dimension.

        Returns:
            int: n_singles + n_doubles, in the concrete sector's C-order
            layout.

        Examples:
            Use ``np.zeros(solver.vector_size())`` for one trial vector.
        """
        return self.n_singles + self.n_doubles

    def _normalize_columns(self, kshift, vectors, nroots):
        """Normalize writable root columns using the sector's spin metric."""
        if nroots is None:
            nroots = self.nroots
        if vectors.shape != (self.vector_size(), nroots):
            raise ValueError(
                'Eigenvectors must have shape (vector_size, nroots).')
        for column in vectors.T:
            norm_sq = self._metric_overlap(kshift, column, column).real
            if norm_sq <= LOOSE_ZERO_TOL:
                raise ValueError('Cannot normalize a zero-norm ADC vector.')
            column /= np.sqrt(norm_sq)
        return vectors

    def get_properties(self, kshift, U, nroots=None, *, energies=None):
        r"""Compute strengths and transition amplitudes for one sector.

        Args:
            kshift (int): Momentum sector of the supplied roots.
            U (ndarray): Eigenvector columns of shape (vector_size(), nroots).
                IP and EA normalize these in place. EE uses a normalized copy.
            nroots (int, optional): Number of roots. Defaults to self.nroots.
            energies (array_like, optional): EE excitation energies in Hartree,
                one per column. May be omitted for the first n saved roots in
                their original order. For charged sectors, supply energies
                to resolve degenerate poles consistently.

        Returns:
            tuple: Real strengths P of shape (nroots,) and amplitudes X. For
            IP/EA, X has shape (nmo, nroots) and P contains spin-summed pole
            strengths. For EE, X contains spin-free transition MO densities of
            shape (nroots, nkpts, nmo, nmo). P contains dimensionless
            oscillator strengths for the selected convention.

        Raises:
            ValueError: Root dimensions or energies are invalid.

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
            >>> mykradcip = KRADCIP(kmf).run(0)
            >>> excitation_results = mykradcip.kernel(1, kptlist=[0])
            >>> strengths, amplitudes = mykradcip.get_properties(
            ...     0, mykradcip.U[0].T.copy(), 1)
            >>> strengths.shape, amplitudes.shape
            ((1,), (2, 1))
        """
        if nroots is None:
            nroots = self.nroots
        if U.shape != (self.vector_size(), nroots):
            raise ValueError('U must have shape (vector_size(), nroots).')
        return self._root_properties(kshift, U, nroots, energies)

    def _sector_backend(self):
        """Use the restricted orbital and amplitude layout in subprocesses."""
        from pyscf.pbc.adc import kadc_parallel
        return kadc_parallel

    def _result_dtype(self):
        """Infer the root and transition dtype from first-order doubles."""
        return np.result_type(self.t2[0])

    _extended_virtual_ladder = False

    @property
    def _needs_vvvv(self):
        """Add a virtual ladder when the extended action couples particles."""
        return (super()._needs_vvvv or
                (self._extended_virtual_ladder and self.method == 'adc(2)-x'))

    _worker_options = ()

    @abstractmethod
    def _worker_blocks(self):
        """Return integral names needed after building shared blocks."""

    @abstractmethod
    def _worker_extra_bytes(self, itemsize):
        """Estimate private bytes beyond the Davidson vectors."""

    def _prepare_worker_arrays(self, arrays):
        """Optionally pack additional blocks before sharing worker arrays."""
