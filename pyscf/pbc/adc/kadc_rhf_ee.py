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

"""Periodic restricted ADC for neutral singlet excitations."""
from itertools import product
import shutil
import time

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.adc import kadc_ee_batch, kadc_ee_terms
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_sector import _KRADCSector
from pyscf.pbc.adc.kadc_tensor import einsum, start_sigma
from pyscf.pbc.lib import kpts_helper


class KRADCEE(_KRADCSector):
    r"""Solve singlet periodic EE-ADC and compute oscillator strengths.

    Args:
        mf (KRHF, Cell or KRADCBase): Reference, periodic cell, or another ADC
            object. kernel() prepares reference amplitudes before solving
            roots. ADC conversion preserves common data and clears sector
            results.
        frozen (int or sequence, optional): KMP2 frozen-space override.
        mo_coeff, mo_occ, mo_energy (sequence[ndarray], optional): Per-k
            orbital overrides. See KRADCBase.__init__ for inheritance and reset
            rules.
        kpts (array_like, optional): Cartesian inverse-Bohr mesh for a Cell;
            shape (nkpts, 3). None uses Gamma. See KRADCBase for shared
            settings.

    Attributes:
        method (str): 'adc(2)', 'adc(2)-x' or 'adc(3)'.
        nworkers (int or None): Maximum independent EE processes.
            None selects automatically using lib.num_threads(), CPU affinity,
            available memory and scratch space. Set 1 for serial sectors.
            Small automatic jobs and customized solvers run serially.
        E (ndarray): Excitation energies in Hartree, shape (nsectors, nroots).
        U (ndarray): Singlet-metric eigenvectors, shape (nsectors, nroots,
            vector_size()).
        X (ndarray): Spin-free transition MO densities, shape (nsectors,
            nroots, nkpts, nmo, nmo).
        T (ndarray): Flattened view of X, shape (nsectors, nroots,
            nkpts*nmo*nmo), or None without properties.
        P (ndarray): Dimensionless oscillator strengths, shape
            (nsectors, nroots).
        oscillator_strength_mode (str): 'supercell' (default) uses molecular
            length-gauge strengths for the whole commensurate supercell.
            'periodic' gives momentum-resolved strengths per primitive cell.
        density_gv (ndarray): Reciprocal vector G, in Cartesian inverse Bohr.
            In periodic mode, finite-transfer strengths use exp[-i(q+G).r],
            q=-kpts[kshift].
        converged (ndarray): Boolean root-convergence flags with E's shape.

    Singles have axes (k_i, i, a); doubles have axes (k_i, k_j, k_a, i, j, a,
    b), with the remaining particle momentum fixed by k_i+k_j-k_a-k_b=kshift
    modulo a reciprocal vector. Vectors concatenate these blocks in C order.
    All saved sector axes follow kptlist order.

    The inherited run() method returns this object for chaining. Use run(0) to
    prepare only the reference, or run(nroots) for all sectors. Use kernel(...,
    kptlist=...) when selecting individual momentum sectors.

    Methods:
        get_imds: Assemble the singles effective Hamiltonian through the ADC
            order.
        renormalize_eigenvectors: Return copies of EE eigenvectors normalized
            in the singlet metric.
        get_diag: Build the diagonal used to precondition EE Davidson
            residuals.
        matvec: Prepare a callable applying the EE effective Hamiltonian at one
            momentum.
        get_trans_moments: Evaluate spin-free EE transition densities,
            flattened by root.
        get_density_operator: Transform the Fourier density operator
            exp[-i(q+G).r] to active MOs.

    Examples:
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
        >>> mykradcee = KRADCEE(kmf).run(0)
        >>> excitation_results = mykradcee.kernel(2, kptlist=[0])
        >>> energies = mykradcee.E
        >>> vectors = mykradcee.U
        >>> strengths = mykradcee.P
        >>> densities = mykradcee.X
        >>> energies.round(6).tolist()
        [[1.756312, 2.102047]]
        >>> vectors.shape, strengths.shape, densities.shape
        ((1, 2, 10), (1, 2), (1, 2, 2, 2, 2))
    """

    _strength_label = 'Osc strength'
    _worker_options = ('density_gv', 'oscillator_strength_mode')
    _keys = _KRADCSector._keys | set(_worker_options) | {'T'}
    oscillator_strength_mode = 'supercell'

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None,
                 mo_energy=None, kpts=None):
        """Copy optical settings only when converting another EE driver."""
        super().__init__(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
        self.density_gv = np.zeros(3)
        if isinstance(mf, KRADCEE):
            self.density_gv = np.array(mf.density_gv, copy=True)
            self.oscillator_strength_mode = mf.oscillator_strength_mode
        self._reset_sector_cache()

    def _reset_sector_cache(self):
        """Discard transfer maps and transition densities from the last run."""
        self._ee_momentum = {}
        self._transition_cache = {}

    def _clear_excitations(self):
        """Clear the flattened density view along with the saved roots."""
        super()._clear_excitations()
        self.T = None

    @property
    def _needs_t2_2(self):
        """Full EE transition densities need doubles even at ADC(2)."""
        return not self.approx_trans_moments or super()._needs_t2_2

    _extended_virtual_ladder = True

    def _worker_blocks(self):
        """Keep blocks for transfer-dependent singles and doubles actions."""
        blocks = {'ovoo', 'ovvv', 'Lov', 'Lvv', 'ovvo', 'oovv', 'ovov'}
        if self.method != 'adc(2)':
            blocks.update(('oooo', 'vvvv'))
        return blocks

    def _worker_extra_bytes(self, itemsize):
        """Budget for singles matrices, couplings and momentum plans."""
        return (3 * itemsize * self.n_singles**2
                + min(_coupling_bytes(self), 256_000_000) + 128_000_000)

    def _prepare_worker_arrays(self, arrays):
        """Share small DF ovvv tensors across EE workers, once per solve."""
        if 'ovvv' in arrays or 'Lov' not in arrays:
            return
        nocc, nvir, nkpts = self.nocc, self.nvir, self.nkpts
        shape = (nkpts, nkpts, nkpts, nocc, nvir, nvir, nvir)
        dtype = arrays['Lov'].dtype
        size = np.prod(shape) * dtype.itemsize
        available = (self.max_memory - lib.current_memory()[0]) * 1e6
        scratch = shutil.disk_usage(lib.param.TMPDIR).free
        if size > min(128e6, available * 0.05, scratch * 0.1):
            return
        blocks = np.empty(shape, dtype=dtype)
        for ki, ka, kb in np.ndindex(shape[:3]):
            kc = self.khelper.kconserv[ki, ka, kb]
            blocks[ki, ka, kb] = _ChemistsERIs.ovvv_df(
                arrays['Lov'][ki, ka], arrays['Lvv'][kb, kc]) / nkpts
        arrays['ovvv'] = blocks
        del arrays['Lov']
        if self.method == 'adc(2)':
            del arrays['Lvv']

    def _shared_imds(self, eris):
        """Reuse the transfer-independent occupied and virtual terms.

        Args:
            eris: MO integrals containing the occupied-virtual blocks.

        Returns:
            tuple or None: Occupied and virtual corrections shared across
            transfers when they fit in memory. Otherwise each sector builds
            its singles block without this cache.
        """
        t2 = self.t2[0]
        if _fits_singles(self, t2):
            return _diagonal_corrections(np.asarray(t2), np.asarray(eris.ovov),
                                         self.khelper.kconserv)

    def _transition_shape(self, nroots):
        """Return the root, momentum and MO axes of the EE density."""
        return (nroots, self.nkpts, self.nmo, self.nmo)

    def _prepare_root_vectors(self, kshift, roots):
        """Store singlet-normalized roots and return them as columns."""
        # EE stores metric-normalized roots even with properties disabled.
        vectors = self.renormalize_eigenvectors(kshift, roots.T, len(roots))
        roots[:] = vectors.T
        return vectors

    def _save_transitions(self, X):
        """Store transition densities and expose their flattened view as T."""
        super()._save_transitions(X)
        if self.compute_properties:
            self._transition_cache = dict(zip(self._kptlist, X))
        self.T = (X.reshape(*self.E.shape, -1)
                  if self.compute_properties else None)

    def get_imds(self, eris=None, kshift=0, *, corrections=None):
        r"""Assemble the singles effective Hamiltonian through the ADC order.

        .. math::
            M_{11} = M^{(0+1)} + \Delta M^{(2)}
                     + \delta_{n,3}\Delta M^{(3)}.

        Args:
            eris (_ChemistsERIs, optional): Pretransformed MO integrals.
                With None, call ao2mo().
            kshift (int): Hole-minus-particle momentum sector.
            corrections (tuple, optional): Occupied and virtual one-body
                corrections produced by _shared_imds for this reference.

        Returns:
            ndarray: A matrix of shape (n_singles, n_singles), using the
            flattened (k_I, I, D) and (k_L, L, A) ordering. All order
            builders accumulate into one tensor to avoid an extra dense
            Hamiltonian allocation per perturbative order.

        Examples:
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
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> with mykradcee.ao2mo() as eris:
            ...     M = mykradcee.get_imds(eris, kshift=1)
            >>> M.shape
            (2, 2)
        """
        if eris is None:
            eris = self.ao2mo()
        # Accumulate each requested order in the same particle-hole tensor.
        M_ph = self._get_adc1_ham(eris, kshift)
        self._get_adc2_ham(eris, kshift, M=M_ph, corrections=corrections)
        if self.method == 'adc(3)':
            self._get_adc3_ham(eris, kshift, M=M_ph)
        H = M_ph.transpose(0, 2, 3, 1, 4, 5).reshape(
            self.n_singles, self.n_singles)
        if self.verbose >= logger.DEBUG:
            logger.debug(self, 'EE singles eigenvalues %s',
                         np.linalg.eigvalsh(H))
        return H

    def renormalize_eigenvectors(self, kshift, U, nroots=None):
        r"""Return copies of EE eigenvectors normalized in the singlet metric.

        The norm is :math:`U_1^\dagger U_1+U_2^\dagger U_2
        -\frac12 U_2^\dagger P_h U_2`. The hole exchange P_h swaps both
        occupied
        orbital and hole k indices. This convention matches the molecular limit
        while retaining the full, uncompressed doubles tensor.

        Args:
            kshift (int): Sector label accepted by the shared normalization
                API.
                The hole-exchange implementation itself does not need this
                index.
            U (ndarray): Columns of shape (vector_size(), nroots). Integer
                input
                is promoted to floating point. The original array is not
                modified.
            nroots (int): Number of columns to normalize; must match U's shape.

        Returns:
            ndarray: Independent normalized eigenvectors with U's shape.

        Raises:
            ValueError: U has the wrong shape or a nonpositive/zero metric
            norm.

        Examples:
            Set two singles amplitudes in the first root (column zero).
            With all doubles zero, the singlet norm is the Euclidean norm.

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
            >>> vectors = np.zeros((mykradcee.vector_size(), 1))
            >>> vectors[:2, 0] = [2.0, 1.0]
            >>> normalized = mykradcee.renormalize_eigenvectors(0, vectors)
            >>> normalized[:2, 0].round(6).tolist()
            [0.894427, 0.447214]
            >>> vectors[:2, 0].tolist()
            [2.0, 1.0]
            >>> divisor = np.sqrt(2.0**2 + 1.0**2)
            >>> np.allclose(normalized[:, 0], vectors[:, 0] / divisor)
            True
        """
        vectors = np.array(U, dtype=np.result_type(U, float), order='F')
        return self._normalize_columns(kshift, vectors, nroots)

    def _metric_overlap(self, kshift, left, right):
        """Evaluate the neutral singlet metric with both hole axes swapped."""
        split = self.n_singles
        bra = left[split:].reshape(self.doubles_shape)
        ket = right[split:].reshape(self.doubles_shape)
        exchanged = ket.swapaxes(0, 1).swapaxes(3, 4)
        return np.vdot(left, right) - 0.5 * np.vdot(bra, exchanged)

    def _root_properties(self, kshift, U, nroots, energies):
        """Contract singlet transition densities with the EE operator.

        Use one positive energy in Hartree per vector. Omitted energies
        require the saved roots at this momentum. Return one strength per
        root and the transition MO densities.
        """
        # Use saved energies only for the corresponding saved eigenvectors.
        if energies is None:
            if self.E is None or kshift not in self._kptlist:
                raise ValueError('Supply excitation energies for these roots.')
            sector = self._kptlist.index(kshift)
            if not np.array_equal(U.T, self.U[sector, :nroots]):
                raise ValueError('Supply energies matching the given vectors.')
            energies = self.E[sector, :nroots]
        energies = np.asarray(energies)
        if (energies.shape != (nroots,) or not np.isrealobj(energies)
                or not np.all(np.isfinite(energies)) or np.any(energies <= 0)):
            raise ValueError('Supply one positive excitation energy per root.')

        X = self.get_trans_moments(kshift, U).reshape(
            self._transition_shape(nroots))
        if self.oscillator_strength_mode == 'supercell':
            dipoles = self._supercell_dipole(kshift)
            moments = einsum('kxpq,nkpq->nx', dipoles, X)
            return (4.0 / 3.0) * energies * (abs(moments)**2).sum(1), X
        if self.oscillator_strength_mode != 'periodic':
            raise ValueError("oscillator_strength_mode must be 'supercell' "
                             "or 'periodic'.")

        # The spin-free singlet transition amplitude carries sqrt(2/Nk).
        transfer = self.density_gv - self.kpts[kshift]
        q2 = np.dot(transfer, transfer)
        if q2 > 1e-24:
            rho = einsum('kpq,nkpq->n', self.get_density_operator(kshift), X)
            return (4 * energies / (self.nkpts * q2)) * abs(rho)**2, X

        velocity = self._velocity_operator()
        moments = einsum('kxpq,nkpq->nx', velocity, X)
        speed2 = (abs(moments)**2).sum(axis=1)
        return 4 * speed2 / (3 * self.nkpts * energies), X

    def _supercell_dipole(self, kshift):
        """Fold molecular AO position integrals into the selected k pairs.

        For transfer kshift, return the electronic dipole in the active MO
        basis with axes (k, Cartesian component, bra MO, ket MO). Evaluate
        one bra image at a time on the commensurate supercell to bound the
        size of the temporary AO integral array.
        """
        from pyscf.pbc.tools import k2gamma

        mesh = k2gamma.kpts_to_kmesh(self.cell, self.kpts,
                                     bound_by_supmol=False)
        if np.prod(mesh) != self.nkpts:
            raise ValueError('Supercell strengths require a full commensurate '
                             'k mesh. Use periodic mode for other meshes.')
        scell, phase = k2gamma.get_phase(self.cell, self.kpts, mesh)
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        nao = self.cell.nao_nr()
        nbas = self.cell.nbas
        dipoles = np.zeros((self.nkpts, 3, nao, nao), dtype=complex)

        # Read one bra cell at a time. The two Bloch phases each include
        # 1/sqrt(Nk), giving the matrix element between supercell orbitals.
        for r in range(self.nkpts):
            shells = (r * nbas, (r + 1) * nbas, 0, scell.nbas)
            row = scell.intor('int1e_r', comp=3, shls_slice=shells)
            row = row.reshape(3, nao, self.nkpts, nao)
            weights = phase[r].conj() * phase[:, ka_by_ki]
            dipoles -= einsum('sk,xasb->kxab', weights, row)
        coeff = self.padded_coeff
        return einsum('kap,kxab,kbq->kxpq', coeff.conj(), dipoles,
                      coeff[ka_by_ki])

    def _velocity_operator(self):
        """Return Cartesian velocities in the active Bloch MO basis.

        The three velocity components connect orbitals at the same k point.
        Include the nonlocal commutator for GTH pseudopotentials before
        transforming the AO derivative integrals into the MO basis.
        """
        from pyscf.pbc.gto.pseudo.ppnl_velgauge import (
            get_gth_pp_nl_velgauge_commutator)

        if len(self.cell._ecpbas):
            raise NotImplementedError(
                'Optical strengths require the velocity commutator for ECPs.')
        # int1e_ipovlp supplies p/i. Include the nonlocal GTH current, as
        # in periodic TD-SCF, before transforming to the padded orbital basis.
        ao = np.asarray(self.cell.pbc_intor('int1e_ipovlp', comp=3,
                                            hermi=0, kpts=self.kpts))
        if self.cell.pseudo:
            ao = ao - get_gth_pp_nl_velgauge_commutator(
                self.cell, np.zeros(3), kpts=self.kpts)
        coeff = self.padded_coeff
        return 1j * einsum('kap,kxab,kbq->kxpq', coeff.conj(), ao, coeff)

    def _get_adc1_ham(self, eris, kshift=0):
        r"""Build the zeroth- and first-order effective Hamiltonian M matrix.

        M denotes the ADC effective Hamiltonian (terminology as in
        doi:10.1063/1.5131771). Here M_ph stores the neutral particle-hole
        singles block, with paired hole/particle row and column indices.

        In the spin-adapted singles basis, the orbital block is

        .. math::
            M^{(0+1)}_{ID,LA} = (\epsilon_D-\epsilon_I)
            \delta_{IL}\delta_{DA} + 2(LA|DI) - (IL|AD)^*.

        Args:
            eris (_ChemistsERIs): Chemists' MO integral blocks, normalized by
                the number of k points.
            kshift (int): Hole-minus-particle momentum sector.

        Returns:
            ndarray: M with axes (k_I, k_L, I, D, L, A), shape (nkpts, nkpts,
            nocc, nvir, nocc, nvir). The particle momenta follow the selected
            sector. No ground-state amplitudes are used.

        Examples:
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
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> with mykradcee.ao2mo() as eris:
            ...     M_ph = mykradcee._get_adc1_ham(eris, kshift=1)
            >>> M_ph.shape
            (2, 2, 1, 1, 1, 1)
        """
        e_occ, e_vir = self.e_occ, self.e_vir
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        M_ph = np.zeros(self._singles_ham_shape, dtype=self.padded_coeff.dtype)
        for ki in range(self.nkpts):
            kd = ka_by_ki[ki]
            # A repeated-index view updates only the i-a diagonal, without
            # constructing identities or full four-index energy tensors.
            diagonal = np.einsum('idid->id', M_ph[ki, ki])
            diagonal += e_vir[kd][None, :] - e_occ[ki][:, None]
        for ki, kl in product(range(self.nkpts), repeat=2):
            kd, ka = ka_by_ki[ki], ka_by_ki[kl]
            M_ph[ki, kl] += 2 * eris.ovvo[kl, ka, kd].transpose(3, 2, 0, 1)
            M_ph[ki, kl] -= eris.oovv[ki, kl, ka].conj().transpose(0, 3, 1, 2)
        return M_ph

    def _get_adc2_ham(self, eris, kshift=0, M=None, corrections=None):
        r"""Accumulate the second-order correction to the singles M matrix.

        M denotes the ADC effective Hamiltonian (terminology as in
        doi:10.1063/1.5131771). Here M_ph stores the neutral particle-hole
        singles block, with paired hole/particle row and column indices.

        The correction contracts first-order doubles amplitudes with MO
        integrals. ADC(2)-x uses the same singles block as ADC(2).

        Args:
            eris (_ChemistsERIs): Active-space MO integral container.
            kshift (int): Hole-minus-particle momentum sector.
            M (ndarray, optional): Existing Hamiltonian tensor to update in
                place. With None, allocate a zero tensor instead.

        Returns:
            ndarray: The updated M, with axes (k_I, k_L, I, D, L, A). If M was
            omitted, this contains only :math:`\Delta M^{(2)}`.

        Examples:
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
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> with mykradcee.ao2mo() as eris:
            ...     M_ph = mykradcee._get_adc1_ham(eris, kshift=1)
            ...     updated = mykradcee._get_adc2_ham(eris, 1, M=M_ph)
            >>> updated is M_ph, updated.shape
            (True, (2, 2, 1, 1, 1, 1))
        """
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        kconserv = self.khelper.kconserv
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        t2, ovov = self.t2[0], eris.ovov
        M_ph = M
        if M_ph is None:
            M_ph = np.zeros(self._singles_ham_shape, dtype=t2.dtype)

        # Keep the original streaming contractions for out-of-core systems.
        if _fits_singles(self, t2):
            return _add_singles(M_ph, np.asarray(t2), np.asarray(ovov),
                                kconserv, ka_by_ki, corrections)

        for kI, kD in enumerate(ka_by_ki):
            M_IL = np.zeros((nocc, nocc), dtype=M_ph.dtype)
            M_DA = np.zeros((nvir, nvir), dtype=M_ph.dtype)
            for ki in range(nkpts):
                # Prototype: 2*t*v - t*v_ex - t_ex*v + 0.5*t_ex*v_ex,
                # plus its adjoint with the external pairs ID and LA swapped.
                # Combine direct and exchange blocks before contracting.
                amp = 2 * t2[kI, ki, kD]
                amp -= t2[ki, kI, kD].swapaxes(0, 1)
                for kL, kA in enumerate(ka_by_ki):
                    ints = -0.5 * ovov[ki, kA, kL].swapaxes(0, 2)
                    ints += ovov[kL, kA, ki]
                    block = einsum('IiDa,LAia->IDLA', amp, ints)
                    M_ph[kI, kL] += block
                    np.conjugate(block, out=block)
                    M_ph[kL, kI] += block.transpose(2, 3, 0, 1)
                    del block, ints
                del amp

                # Sum the occupied and virtual corrections for kI == kL.
                # Each exchange swaps both the orbital and its k point.
                for ka in range(nkpts):
                    kb = kconserv[kI, ka, ki]
                    ints = (ovov[kI, ka, ki]
                            - 0.5 * ovov[kI, kb, ki].swapaxes(1, 3))
                    M_IL -= einsum('Iiab,Laib->IL', t2[kI, ki, ka], ints)
                for kj in range(nkpts):
                    ints = (ovov[ki, kD, kj]
                            - 0.5 * ovov[kj, kD, ki].swapaxes(0, 2))
                    M_DA -= einsum('ijDa,iAja->DA', t2[ki, kj, kD], ints)

            # Prototype: M[IDLA] += (M_IL + M_IL.H) * delta[D,A]
            #                     + delta[I,L] * (M_DA + M_DA.H).
            # Repeated indices give writable views on the spectator diagonal.
            occ = np.einsum('IDLD->ILD', M_ph[kI, kI])
            vir = np.einsum('IDIA->IDA', M_ph[kI, kI])
            occ += (M_IL + M_IL.conj().T)[:, :, None]
            vir += M_DA + M_DA.conj().T

        return M_ph

    def _get_adc3_ham(self, eris, kshift=0, M=None):
        r"""Accumulate the third-order correction to the singles M matrix.

        M denotes the ADC effective Hamiltonian (terminology as in
        doi:10.1063/1.5131771). Here M_ph stores the neutral particle-hole
        singles block, with paired hole/particle row and column indices.

        Ground-state singles and first-/second-order doubles enter the
        contractions in SINGLES_3. EEContractions retains independent k
        axes and selects the conjugations for complex Bloch orbitals.

        Args:
            eris (_ChemistsERIs): Active-space MO integrals or DF factors.
            kshift (int): Hole-minus-particle momentum sector.
            M (ndarray, optional): Existing Hamiltonian tensor to update in
                place. With None, allocate a zero tensor instead.

        Returns:
            ndarray: The updated M, shape _singles_ham_shape. If M was omitted,
            the result contains only :math:`\Delta M^{(3)}`.

        Examples:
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
            >>> mykradcee.method = 'adc(3)'
            >>> mykradcee = mykradcee.run(0)
            >>> with mykradcee.ao2mo() as eris:
            ...     M_ph = mykradcee._get_adc1_ham(eris, kshift=1)
            ...     updated = mykradcee._get_adc3_ham(eris, 1, M=M_ph)
            >>> updated is M_ph, updated.shape
            (True, (2, 2, 1, 1, 1, 1))
        """
        M_ph = M
        if M_ph is None:
            M_ph = np.zeros(self._singles_ham_shape, dtype=self.t2[0].dtype)
        context = kadc_ee_batch.EEContractions(self, eris, kshift)
        # Keep the scalar planner for out-of-core and large orbital blocks.
        workspace = (self.max_memory - lib.current_memory()[0]) * 1e6
        if 1600 * max(self.nocc, self.nvir)**4 < workspace:
            kadc_ee_batch.singles_matrix(
                context, kadc_ee_terms.SINGLES_3['ss'], M_ph)
            return M_ph
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        # Fix the external particle-hole momenta before summing internal lines.
        for ki, kl in product(range(self.nkpts), repeat=2):
            momenta = dict(I=ki, D=ka_by_ki[ki], L=kl, A=ka_by_ki[kl])
            for term in kadc_ee_terms.SINGLES_3.get('ss', ()):
                output = term[1].split('->')[1]
                if len(output) == 2 and ki != kl:
                    continue
                signs = {'IDLA': (1, -1, -1, 1),
                         'IL': (1, -1), 'DA': (-1, 1)}[output]
                fixed = {x: momenta[x] for x in output}
                value = context.contract(term, fixed, signs)
                if value is None:
                    continue
                # Prototype: delta[D,A] * value[IL] or delta[I,L] * value[DA].
                # Add two-index terms only on their spectator diagonal.
                block = M_ph[ki, kl]
                if output == 'IL':
                    occ = np.einsum('IDLD->ILD', block)
                    occ += value[:, :, None]
                elif output == 'DA':
                    vir = np.einsum('IDIA->IDA', block)
                    vir += value
                else:
                    block += value

        return M_ph

    def get_diag(self, kshift=0, imds=None, eris=None):
        r"""Build the diagonal used to precondition EE Davidson residuals.

        Singles use the real diagonal of the effective Hamiltonian M_11.
        Doubles use zeroth-order energy differences,
        :math:`\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j`, with the fourth k
        point fixed by the selected momentum sector. ADC(2)-x and ADC(3)
        doubles interaction corrections remain in matvec; this preconditioner
        omits them and is therefore an approximate diagonal.

        Args:
            kshift (int): Hole-minus-particle momentum sector, default zero.
            imds (ndarray, optional): Precomputed singles matrix, shape
                (n_singles, n_singles). With None, call get_imds().
            eris (_ChemistsERIs, optional): Integrals used if imds is absent.
                With both absent, get_imds() transforms the integrals.

        Returns:
            ndarray: Diagonal of length vector_size(), ordered as flattened
            singles followed by doubles. The dtype accommodates imds and t2[0],
            although the energy entries are real.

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
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> with mykradcee.ao2mo() as eris:
            ...     M = mykradcee.get_imds(eris, kshift=1)
            ...     diagonal = mykradcee.get_diag(1, M, eris)
            >>> M.shape, diagonal.shape
            ((2, 2), (10,))
            >>> bool(np.allclose(diagonal[:mykradcee.n_singles], M.diagonal()))
            True
        """
        M_ph = self.get_imds(eris, kshift) if imds is None else imds
        dtype = np.result_type(self.t2[0], M_ph)
        diagonal = np.empty(self.vector_size(), dtype=dtype)
        diagonal[:self.n_singles] = np.diagonal(M_ph).real
        self._doubles_diagonal(
            kshift, out=diagonal[self.n_singles:].reshape(self.doubles_shape))
        return diagonal

    def gen_matvec(self, kshift, imds=None, eris=None):
        """Build the singles block and doubles diagonal once per transfer.

        Args:
            kshift (int): Momentum transfer index for the neutral excitation.
            imds: Singles matrix for this transfer, a pair of occupied and
                virtual corrections from _shared_imds(), or None to build
                the matrix from the reference.
            eris: MO integral owner. Defaults to the result of ao2mo().

        Returns:
            tuple: A callable that maps a flat trial vector to its sigma
            vector and the diagonal used by the Davidson preconditioner.
        """
        if eris is None:
            eris = self.ao2mo()
        if isinstance(imds, tuple):
            imds = self.get_imds(eris=eris, kshift=kshift, corrections=imds)
        elif imds is None:
            imds = self.get_imds(eris=eris, kshift=kshift)
        diag = self.get_diag(kshift, imds, eris)
        return self.matvec(kshift, imds, eris, diagonal=diag), diag

    def matvec(self, kshift, imds=None, eris=None, *, diagonal=None):
        r"""Prepare a callable applying the EE effective Hamiltonian at one
        momentum.

        The action evaluates :math:`\sigma=M(k)r` through the selected ADC
        order using full singles/doubles vectors. DF ovvv blocks are
        reconstructed on demand and share the bounded contraction cache
        across trial vectors.

        Args:
            kshift (int): Hole-minus-particle momentum sector.
            imds (ndarray, optional): Precomputed singles matrix, shape
                (n_singles, n_singles). None builds it with get_imds(eris,
                kshift).
            eris (_ChemistsERIs, optional): Active integrals or DF factors.
                With None, transform them using ao2mo().
            diagonal (ndarray, optional): Shared preconditioner from get_diag.
                Treat it as read-only for the lifetime of this action.

        Returns:
            callable: Function accepting a flat vector of length vector_size()
            and returning a new sigma vector of the same length. Integral
            scratch
            files supplied by the caller must remain open while it is used.

        Examples:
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
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> with mykradcee.ao2mo() as eris:
            ...     action = mykradcee.matvec(0, eris=eris)
            ...     sigma = action(np.ones(mykradcee.vector_size()))
            >>> sigma.shape
            (10,)
        """

        n_singles = self.n_singles
        if eris is None:
            eris = self.ao2mo()
        if diagonal is None:
            doubles_diagonal = self._doubles_diagonal(kshift)
        else:
            doubles_diagonal = diagonal[n_singles:].real.reshape(
                self.doubles_shape)

        M_ph = self.get_imds(eris, kshift) if imds is None else imds

        context = kadc_ee_batch.EEContractions(self, eris, kshift)

        maps = self._momentum_maps(kshift)
        chunk_size = _coupling_chunk(self)
        if chunk_size > 0:
            add_couplings = _batched_couplings(context, maps, chunk_size)
        else:
            add_couplings = _block_couplings(eris, context, maps)

        def apply_hamiltonian(r):
            r"""Apply the captured EE Hamiltonian to one trial vector.

            Args:
                r (ndarray): Length-vector_size() singles-then-doubles response
                    vector, with both blocks in C-flattened order. Input is not
                    modified.

            Returns:
                ndarray: Sigma vector in the same layout, including the singles
                matrix, zeroth-order doubles energies, coupling terms and the
                ADC(2)-x/ADC(3) corrections selected by the enclosing solver.
            """
            cput0 = (time.process_time(), time.time())
            log = logger.Logger(self.stdout, self.verbose)

            sigma, r1, r2, s1, s2 = start_sigma(
                M_ph, r, self.singles_shape, self.doubles_shape,
                np.result_type(self.t2[0], M_ph, r))
            np.multiply(doubles_diagonal, r2, out=s2)

            add_couplings(s1, s2, r1, r2)

            # Apply the extra doubles and coupling terms at the requested
            # order.
            if self.method in ('adc(2)-x', 'adc(3)'):
                self._add_sigma_terms(
                    s1, s2, r1, r2, context, kadc_ee_terms.SIGMA_2X)
            if self.method == 'adc(3)':
                self._add_sigma_terms(
                    s1, s2, r1, r2, context, kadc_ee_terms.SIGMA_3)

            log.timer_debug1('completed sigma vector calculation', *cput0)

            return sigma

        return apply_hamiltonian

    def get_trans_moments(self, kshift, U=None):
        r"""Evaluate spin-free EE transition densities, flattened by root.

        Instead of constructing the full transition-operator matrix, contract
        the
        normalized response amplitudes with the ADC-order transition terms.
        Each pair connects hole momentum k to particle momentum ka_by_ki[k].
        The resulting T is the flattened density X for these particular roots.

        Args:
            kshift (int): Hole-minus-particle momentum sector.
            U (ndarray, optional): Eigenvector columns of shape
                (vector_size(), nroots). A normalized copy is used; U is
                unchanged.
                With None, read densities cached by an earlier property-enabled
                kernel run for this sector.

        Returns:
            ndarray: Complex/real transition densities of shape
            (nroots, nkpts*nmo*nmo), in k,p,q C order. The returned array is a
            view
            of the cached density tensor; treat it as read-only when reusing
            caches.
            Higher-order terms follow method and approx_trans_moments.

        Raises:
            ValueError: U is absent and a saved solver run/cached sector is
            missing.

        Examples:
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
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> excitation_results = mykradcee.kernel(2, kptlist=[0])
            >>> mykradcee.get_trans_moments(0).shape
            (2, 8)
        """
        if U is None:
            if self.U is None or kshift not in self._transition_cache:
                raise ValueError('Supply eigenvectors or run kernel first.')
            return self._transition_cache[kshift].reshape(
                self._transition_cache[kshift].shape[0], -1)
        U = self.renormalize_eigenvectors(kshift, U, U.shape[1])
        # Select the transition-density contractions for this ADC order.
        context = kadc_ee_batch.EEContractions(self, kshift=kshift)
        tables = [kadc_ee_terms.TRANSITION_2]
        if self.method in ('adc(2)-x', 'adc(3)'):
            tables.append(kadc_ee_terms.TRANSITION_2X)
        if self.method == 'adc(3)':
            tables.append(kadc_ee_terms.TRANSITION_3)
        densities = np.zeros(
            (U.shape[1], self.nkpts, self.nmo, self.nmo),
            dtype=np.result_type(U, self.t2[0]))
        occupied, virtual = slice(None, self.nocc), slice(self.nocc, None)
        # Insert one root into the contraction context and fill its MO density.
        for root in range(U.shape[1]):
            context.data.update(
                r1=U[:self.n_singles, root].reshape(self.singles_shape),
                r2=U[self.n_singles:, root].reshape(self.doubles_shape))
            for table in tables:
                for target, terms in table.items():
                    # Targets retain the molecular reference's block names.
                    is_virtual = target.startswith('TY[nocc:')
                    rows = virtual if is_virtual else occupied
                    cols = virtual if target.endswith('nocc:]') else occupied
                    kadc_ee_batch.accumulate(
                        context, terms, densities[root, :, rows, cols])
        self._transition_cache[kshift] = densities
        return densities.reshape(U.shape[1], -1)

    def get_density_operator(self, kshift):
        r"""Transform the Fourier density operator exp[-i(q+G).r] to active
        MOs.

        For q=-kpts[kshift] and G=density_gv, the AO-pair Fourier transform is
        evaluated with coefficients at k and ka_by_ki[k]. G is Cartesian,
        in inverse Bohr. At q+G=0 this is the number operator. Its
        inelastic response vanishes up to the approximation/numerical accuracy.

        Args:
            kshift (int): Sector fixing physical q and the particle momentum
                map.

        Returns:
            ndarray: Complex operator matrices of shape (nkpts, nmo, nmo), with
            bra MOs at k and ket MOs at ka_by_ki[k]. No 1/nkpts strength
            normalization
            is included here; get_properties() applies it after contraction.

        Examples:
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
            >>> mykradcee.get_density_operator(0).shape
            (2, 2, 2)
        """
        from pyscf.pbc.df import ft_ao
        coeff = self.padded_coeff
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        q = -self.kpts[kshift]
        operator = np.empty(
            (self.nkpts, self.nmo, self.nmo), dtype=np.complex128)
        # Transform each momentum-matched AO pair density to the MO basis.
        for ki, ka in enumerate(ka_by_ki):
            ao = ft_ao.ft_aopair(
                self.cell,
                np.asarray(self.density_gv).reshape(1, 3),
                kpti_kptj=np.array([self.kpts[ki], self.kpts[ka]]),
                q=q)[0]
            operator[ki] = coeff[ki].conj().T @ ao @ coeff[ka]
        return operator

    def _momentum_maps(self, kshift):
        r"""Construct or reuse the neutral-sector particle-momentum lookup
        tables.

        Args:
            kshift (int): Hole-minus-particle sector index, in [0, nkpts).

        Returns:
            tuple: Particle map ka_by_ki, inverse hole map ki_by_ka,
            and the doubles lookup. For singles, ki - ka = kshift.
            doubles[ki, ka, kj] selects kb with ki-ka+kj-kb=kshift modulo
            a reciprocal vector. Shapes are (nkpts,), (nkpts,) and (nkpts,)*3.
            Maps are cached per sector until kernel() clears them.

        Raises:
            ValueError: The supplied mesh is not closed under the required
                momentum combinations within the lattice-coordinate tolerance.
        """
        if kshift not in self._ee_momentum:
            ka_by_ki = self.khelper.kconserv[:, kshift, 0].copy()
            ki_by_ka = np.empty_like(ka_by_ki)
            ki_by_ka[ka_by_ki] = np.arange(self.nkpts)
            lattice = self.cell.lattice_vectors() / (2 * np.pi)
            kpts = self.kpts
            # Match the fourth momentum modulo a reciprocal lattice vector.
            momenta = (kpts[:, None, None, :] - kpts[:, None, :]
                       + kpts - kpts[kshift])
            doubles = np.full((self.nkpts,) * 3, -1, dtype=int)
            for index, kpt in enumerate(kpts):
                scaled = einsum('wx,klmx->wklm', lattice, momenta - kpt)
                mask = np.sum(abs(scaled - np.rint(scaled)), axis=0) < 1e-9
                doubles[mask] = index
            if np.any(doubles < 0):
                raise ValueError('K-point mesh is not closed under momentum '
                                 'conservation for this excitation shift.')
            self._ee_momentum[kshift] = ka_by_ki, ki_by_ka, doubles
        return self._ee_momentum[kshift]

    def _doubles_diagonal(self, kshift, out=None):
        r"""Build the zeroth-order EE doubles energy differences for one
        sector.

        Args:
            kshift (int): Sector used to determine the unstored fourth
                momentum.
            out (ndarray, optional): Destination with shape doubles_shape.

        Returns:
            ndarray: Shape doubles_shape, ordered as (k_i,k_j,k_a,i,j,a,b),
            with
            entries epsilon_a(k_a)+epsilon_b(k_b)-epsilon_i(k_i)-epsilon_j(k_j)
            in Hartree. With out omitted, allocate in the orbital energy dtype.
        """
        e_occ, e_vir = self.e_occ, self.e_vir
        _, _, kconserv = self._momentum_maps(kshift)
        if out is None:
            dtype = np.result_type(e_occ, e_vir)
            out = np.empty(self.doubles_shape, dtype=dtype)
        # Fix one hole momentum to bound the temporary virtual-pair array.
        for ki in range(self.nkpts):
            occupied = e_occ[ki, :, None] + e_occ[:, None, :]
            virtual = (e_vir[None, :, :, None]
                       + e_vir[kconserv[ki].T][:, :, None, :])
            np.subtract(virtual[:, :, None, None, :, :],
                        occupied[:, None, :, :, None, None], out=out[ki])
        return out

    def _add_sigma_terms(self, s1, s2, r1, r2, context, table):
        r"""Accumulate table-driven higher-order singles and doubles matrix
        actions.

        Args:
            s1, s2 (ndarray): Writable sigma tensors shaped singles_shape and
                doubles_shape. Contributions are added in place.
            r1, r2 (ndarray): Response blocks in those same shapes. Stored in
                context.data so each contraction uses the current trial vector.
            context (EEContractions): Reference/integral context at the
                selected sector, with reusable ground-only contraction caches.
            table (dict): Lists of term triples under the s1/s2 output keys.
                See kadc_ee_terms for coefficient and orbital-label
                conventions.

        Returns:
            None: Update s1/s2 and the response entries of context.data. Each
            term
            sums only the momentum assignments allowed by the conserved sector.
        """
        context.data.update(r1=r1, r2=r2)
        kadc_ee_batch.accumulate(context, table.get('s1', ()), s1)
        kadc_ee_batch.accumulate(
            context, table.get('s2', ()), s2, doubles=True)

    @property
    def singles_shape(self):
        r"""Describe the neutral singles tensor before C-order flattening.

        Returns:
            tuple[int]: (nkpts, nocc, nvir), with axes (k_i, i, a). The
            selected
            kshift fixes k_a from k_i-k_a=kshift; it is not another independent
            tensor axis. See _momentum_maps() for the explicit lookup.

        Examples:
            Reshape the singles part of a sector vector with
            ``vector[:solver.n_singles].reshape(solver.singles_shape)``.
        """
        return (self.nkpts, self.nocc, self.nvir)

    @property
    def doubles_shape(self):
        r"""Describe the neutral doubles tensor before C-order flattening.

        Returns:
            tuple[int]: (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir), with
            axes
            (k_i, k_j, k_a, i, j, a, b). The k_b momentum follows conservation
            in the selected sector. No orbital-pair permutation symmetry is
            used
            to compress this tensor.

        Examples:
            Reshape ``vector[solver.n_singles:]`` to ``solver.doubles_shape``
            to recover the momentum and orbital axes.
        """
        return (self.nkpts,) * 3 + (self.nocc,) * 2 + (self.nvir,) * 2

    @property
    def _singles_ham_shape(self):
        r"""Describe the orbital tensor used while assembling the singles M
        matrix.

        Returns:
            tuple[int]: (nkpts, nkpts, nocc, nvir, nocc, nvir), whose axes are
            (k_i, k_l, i, a, l, b). get_imds() groups (k_i,i,a) and (k_l,l,b)
            into its row and column indices only after all order corrections.
        """
        return (self.nkpts, self.nkpts, self.nocc, self.nvir,
                self.nocc, self.nvir)


def _fits_singles(adc, t2):
    """Allow two in-memory doubles arrays and contraction workspace."""
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    return 6 * t2.nbytes < available


def _diagonal_corrections(t2, ovov, kconserv):
    """Compute both one-body corrections indexed by their own momentum."""
    occupied, virtual = [], []
    k = np.arange(len(kconserv))
    for ki in k:
        kb = kconserv[ki].T
        ints = (ovov[ki].swapaxes(0, 1)
                - 0.5 * ovov[ki, kb, k[:, None]].swapaxes(3, 5))
        occ = -np.einsum('xyIiab,xyLaib->IL', t2[ki], ints)
        occupied.append(occ + occ.conj().T)
        ints = ovov[:, ki]
        ints = ints - 0.5 * ints.swapaxes(0, 1).swapaxes(2, 4)
        vir = -np.einsum('xyijDa,xyiAja->DA', t2[:, :, ki], ints)
        virtual.append(vir + vir.conj().T)
    return np.asarray(occupied), np.asarray(virtual)


def _add_singles(matrix, t2, ovov, kconserv, ka_by_ki, corrections=None):
    """Batch the inner momentum sums for the ADC(2) singles correction.

    x and y denote the internal hole and external spectator momenta in
    the first contraction. In the diagonal corrections both are summed.
    """
    if corrections is None:
        corrections = _diagonal_corrections(t2, ovov, kconserv)
    occupied, virtual = corrections
    k = np.arange(len(ka_by_ki))
    direct = ovov[k, ka_by_ki, :]
    exchange = ovov[:, ka_by_ki, k].transpose(1, 0, 4, 3, 2, 5)
    integrals = direct - 0.5 * exchange
    for ki, kd in enumerate(ka_by_ki):
        amp = 2 * t2[ki, :, kd] - t2[:, ki, kd].swapaxes(1, 2)
        block = np.einsum('xIiDa,yxLAia->yIDLA', amp, integrals)
        matrix[ki] += block
        matrix[:, ki] += block.conj().transpose(0, 3, 4, 1, 2)

        occ_view = np.einsum('IDLD->ILD', matrix[ki, ki])
        vir_view = np.einsum('IDIA->IDA', matrix[ki, ki])
        occ_view += occupied[ki, :, :, None]
        vir_view += virtual[kd]
    return matrix


def _coupling_bytes(adc):
    """Budget gathered integrals, conjugates, exchanges and index arrays."""
    o, v, n = adc.nocc, adc.nvir, adc.nkpts
    item = np.dtype(adc.t2[0].dtype).itemsize
    return n**3 * (item * (3*o*v*(o**2 + v**2) + 10*o**2*v**2) + 12*8)


def _coupling_chunk(adc):
    """Bound simultaneous triple gathers by the available workspace."""
    count = adc.nkpts**3
    available = min(256e6, (adc.max_memory - lib.current_memory()[0]) * 5e5)
    capacity = int(available // (_coupling_bytes(adc) // count))
    return min(count, capacity, adc.momentum_chunk_size or count)


def _batched_couplings(context, maps, chunk):
    """Gather conserving triples in doubles order, reusing small batches."""
    ka_by_ki, ki_by_ka, kconserv_r2 = maps
    nkpts = len(ka_by_ki)
    contract = context.contract_batch
    packed = None

    def prepare(start, stop):
        ki, kj, kc = np.unravel_index(np.arange(start, stop), (nkpts,) * 3)
        kd = kconserv_r2[ki, kc, kj]
        pair = (kj * nkpts + ki) * nkpts + kd
        holes = (kj * nkpts + ki) * nkpts + kc
        particles = (ki * nkpts + kj) * nkpts + kd
        ovvv = context.gather('ovvv', (ki, kc, ka_by_ki[kj]))
        ovoo = context.gather('ovoo', (ki, kc, kj))
        return (kj, ki_by_ka[kd], pair, holes, particles,
                ovvv, ovoo, ovvv.conj(), ovoo.conj())

    def add(s1, s2, r1, r2):
        nonlocal packed
        r2 = r2.reshape((-1, *r2.shape[3:]))
        s2 = s2.reshape(r2.shape)
        for start in range(0, nkpts**3, chunk):
            stop = min(start + chunk, nkpts**3)
            batch = packed if packed is not None else prepare(start, stop)
            if chunk == nkpts**3:
                packed = batch
            (kj, kl, pair, holes, particles,
             ovvv, ovoo, ovvv_conj, ovoo_conj) = batch
            coupling = contract('tJa,tICaD->tIJCD', r1[kj], ovvv_conj)
            coupling -= contract('tlD,tICJl->tIJCD', r1[kl], ovoo_conj)
            s2[start:stop] += coupling
            # Pair exchange is a permutation, even across batch boundaries.
            s2[pair] += coupling.transpose(0, 2, 1, 4, 3)
            partner = r2[pair]
            exchanged = 2 * partner.swapaxes(3, 4) - r2[holes]
            np.add.at(s1, kj, contract('tJICD,tICaD->tJa', exchanged, ovvv))
            exchanged = r2[particles] - 2 * partner.swapaxes(1, 2)
            np.add.at(s1, kl, contract('tIJDC,tICJl->tlD', exchanged, ovoo))

    return add


def _block_couplings(eris, context, maps):
    """Stream orbital blocks when a single batch exceeds the budget."""
    ka_by_ki, ki_by_ka, kconserv_r2 = maps
    nkpts = len(ka_by_ki)

    def add(s1, s2, r1, r2):
        # Read each integral block once for both directions of coupling.
        for kI, kJ, kC in kpts_helper.loop_kkk(nkpts):
            kD = kconserv_r2[kI, kC, kJ]
            ka = ka_by_ki[kJ]
            kl = ki_by_ka[kD]
            if eris.ovvv is None:
                ovvv = context.get_block('ovvv', (kI, kC, ka, kD))
            else:
                ovvv = eris.ovvv[kI, kC, ka]
            ovoo = eris.ovoo[kI, kC, kJ]

            # Prototype: s2[IJCD] += B[IJCD] + B[JIDC], where
            # B[IJCD] = r[Ja] * (IC|aD)* - r[lD] * (IC|Jl)*.
            # Scatter the same contraction to both momentum blocks.
            coupling = einsum('Ja,ICaD->IJCD', r1[kJ], ovvv.conj())
            coupling -= einsum('lD,ICJl->IJCD', r1[kl], ovoo.conj())
            s2[kI, kJ, kC] += coupling
            s2[kJ, kI, kD] += coupling.transpose(1, 0, 3, 2)

            # Prototype: s1[Ja] += (2*r[JIDC] - r[JICD]) * (IC|aD)
            #            s1[lD] += (r[IJDC] - 2*r[JIDC]) * (IC|Jl).
            # Align exchanged orbital and momentum axes before summing.
            exchanged = (2 * r2[kJ, kI, kD].swapaxes(2, 3)
                         - r2[kJ, kI, kC])
            s1[kJ] += einsum('JICD,ICaD->Ja', exchanged, ovvv)
            exchanged = (r2[kI, kJ, kD]
                         - 2 * r2[kJ, kI, kD].swapaxes(0, 1))
            s1[kl] += einsum('IJDC,ICJl->lD', exchanged, ovoo)

    return add
