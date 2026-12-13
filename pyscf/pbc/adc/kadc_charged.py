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

"""Batched matrix actions for periodic electron removal and attachment.

IP removes an electron (1h and 2h1p). EA adds one (1p and 2p1h).
Both actions split one Davidson vector into r1 and r2, form sigma1 and
sigma2, then return a flat vector. The IP sign is applied once at the end.

Index conventions:
    In einsum strings i,j,k,h,m are holes and a,b,d,w,x,y,z are particles.
    The leading t enumerates momentum assignments. In Python, kj and ka
    are arrays of mesh indices for orbitals j and a. The t in t2_1 denotes
    a ground-state amplitude; the suffix 1 denotes perturbation order.
    r1 and r2 are blocks of one trial column of Y. The numbers label
    configuration classes, not perturbation orders.

References:
    Banerjee and Sokolov, J. Chem. Phys. 154, 074105 (2021), Sec. III A-B,
    doi:10.1063/5.0040317. See the precomputed singles blocks and sigma
    algorithm in steps 3-4.
    Banerjee and Sokolov, J. Chem. Theory Comput. 18, 5337 (2022),
    Eqs. (4)-(8), doi:10.1021/acs.jctc.2c00565. Plus denotes EA and minus
    denotes IP. The periodic driver stores the eigenvectors Y as U.
"""

import numpy as np
from scipy.linalg import eigh

from pyscf import lib
from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc import tools
from pyscf.pbc.mp.kmp2 import padding_k_idx
from pyscf.pbc.adc import kadc_rdm
from pyscf.pbc.adc.kadc_sector import _KRADCSector
from pyscf.pbc.adc.kadc_tensor import einsum, start_sigma
from pyscf.pbc.adc.kadc_momentum import MomentumContractions


def _grids(n, rank, chunk):
    """Enumerate the free momentum axes without allocating a full mesh.

    Args:
        n (int): Number of points on each momentum axis.
        rank (int): Two for the base action, three for higher orders.
        chunk (int): Maximum assignments yielded together.

    Yields:
        tuple: One integer vector per free axis in C order.

    Examples:
        >>> from pyscf.pbc.adc.kadc_charged import _grids
        >>> [k.tolist() for k in next(_grids(2, 2, 3))]
        [[0, 0, 1], [0, 1, 0]]
    """
    size = n**rank
    for start in range(0, size, chunk):
        flat = np.arange(start, min(start + chunk, size))
        yield np.unravel_index(flat, (n,) * rank)


def make_action(adc, eris, shift, singles, madelung):
    """Prepare the restricted charged ADC action at one momentum.

    Args:
        adc (KRADCIP or KRADCEA): Driver with reference amplitudes.
        eris: Active MO integrals or density-fitting factors. Keep their
            owner open for the lifetime of the returned callable.
        shift (int): Index of the external hole or particle momentum.
        singles (ndarray): Selected 1h-1h or 1p-1p block of M, already
            sliced at shift. Its dimension is nocc for IP and nvir for EA.
        madelung (float or None): Finite-size correction in Hartree for
            the doubles block of ADC(2)-x and ADC(3).

    Returns:
        callable: Apply M to a flat trial vector. Stream orbital slices
        when a single momentum assignment exceeds the batch budget.

    Notes:
        Pairs of free momenta identify unique doubles rows. The third
        momentum in higher-order terms is summed into those rows. The
        context caches ground tensors across Davidson calls. Each call
        allocates its own output and leaves the input unchanged.

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import adc, gto
        >>> cell = gto.M(atom='He 0 0 0', a=3*np.eye(3), verbose=0,
        ...              basis=[[0, (1., 1.)], [0, (.5, 1.)]])
        >>> model = adc.KRADCIP(cell).run(0)
        >>> with model.ao2mo() as eris:
        ...     action, diag = model.gen_matvec(0, eris=eris)
        ...     action(np.ones_like(diag)).shape == diag.shape
        True
    """
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    method = adc.method
    # Budget gathered orbital blocks, exchange partners and intermediates.
    block_size = adc.n_singles**2 * nocc * nvir
    if method != 'adc(2)':
        ladder_size = adc.n_singles**4
        block_size = max(block_size, nocc**2 * nvir**2, ladder_size)
    if method == 'adc(3)':
        block_size = max(block_size, nocc**3 * nvir, nocc * nvir**3)
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    bytes_per_assignment = 512 + 16 * 24 * block_size
    batch_size = int(min(128e6, available * 0.2) // bytes_per_assignment)
    streaming = batch_size < 1
    if streaming:
        stream = adc._stream
    else:
        batch_size = min(batch_size, adc.momentum_chunk_size or batch_size)
        context = MomentumContractions(
            adc, eris, shift, t1=adc.t1 or (None, None),
            t2=adc.t2 or (None, None), cache_bytes=int(available * 0.1))
    pole_sign = adc._pole_sign
    singles_shape = adc.singles_shape
    doubles_shape = adc.doubles_shape
    log = logger.new_logger(adc)

    def sigma(trial):
        """Apply all terms selected by the ADC order to one trial vector.

        Returns:
            ndarray: Complex singles followed by C-flattened doubles.
            The IP sign converts removal poles to ionization energies.
        """
        start = logger.process_clock(), logger.perf_counter()
        dtype = np.result_type(singles, trial, complex)
        sigma_vector, r1, r2, sigma1, sigma2 = start_sigma(
            singles, trial, singles_shape, doubles_shape, dtype,
            zero_doubles=streaming)
        if streaming:
            stream.apply_base(adc, eris, shift, r1, r2, sigma1, sigma2)
            if method != 'adc(2)':
                stream.apply_doubles(adc, eris, shift, r2, sigma2)
            if method == 'adc(3)':
                stream.apply_third_order_coupling(
                    adc, eris, shift, r1, r2, sigma1, sigma2)
        else:
            for pair in _grids(nkpts, 2, batch_size):
                adc._apply_base(context, *pair, r1, r2, sigma1, sigma2)
            if method != 'adc(2)':
                for triple in _grids(nkpts, 3, batch_size):
                    adc._apply_doubles(context, *triple, r2, sigma2)
                    if method == 'adc(3)':
                        adc._apply_third_order_coupling(
                            context, *triple, r1, r2, sigma1, sigma2)
        if madelung is not None:
            sigma2 -= pole_sign * madelung * r2
        if pole_sign < 0:
            sigma_vector *= pole_sign
        log.timer_debug1('completed sigma vector calculation', *start)
        return sigma_vector

    return sigma


class _KRADCCharged(_KRADCSector):
    """Shared kernel conventions for electron attachment and removal.

    Both sectors project normalized roots onto one-electron transition
    moments. IP exchanges two holes in the normalization metric and EA
    exchanges two particles. Both use the same exchange operation on
    the final two orbital axes and their corresponding momentum indices.

    Each subclass owns its tensor dimensions, contraction kernels and
    sign convention. The shared action schedules their momentum batches.

    Methods:
        get_imds: Build all one-hole or one-particle singles blocks.
        get_diag: Assemble the preconditioner in the packed basis.
        gen_matvec: Prepare one matrix action and Davidson diagonal.
        get_trans_moments: Assemble the charged transition matrix.
    """

    _strength_label = 'Spec factor'

    make_rdm1_eigenvectors = kadc_rdm.make_rdm1_eigenvectors
    _make_rdm1 = kadc_rdm._make_rdm1
    make_rdm1 = kadc_rdm.make_rdm1

    def _worker_extra_bytes(self, itemsize):
        """Reserve space for charged momentum batches of four-index ERIs."""
        return itemsize * self.nkpts**2 * self.nmo**4

    def _project_guess(self, vector, kshift):
        """Remove frozen and padded orbitals from a restricted trial vector."""
        split = self.n_singles
        singles = vector[:split]
        doubles = vector[split:].reshape(self.doubles_shape)
        singles, doubles = self._mask_frozen(singles, doubles, kshift,
                                             const=0.0)
        vector[:split] = singles
        vector[split:] = doubles.ravel()

    def _mask_frozen(self, singles, doubles, kshift, const=0.0):
        """Keep active entries in the singles and spectator-pair layout.

        The repeated orbital space is occupied for IP and virtual for EA.
        The spectator is in the other space. Only the two independent
        k indices are stored. Momentum conservation fixes the last one.
        """
        pair, spectator = self._pair_and_spectator(*padding_k_idx(self))
        active_singles = np.full_like(singles, const)
        active_doubles = np.full_like(doubles, const)
        active_singles[pair[kshift]] = singles[pair[kshift]]
        partners = self.khelper.kconserv[kshift]
        for first, second in np.ndindex(self.nkpts, self.nkpts):
            third = partners[second, first]
            idx = np.ix_([first], [second], spectator[first],
                         pair[second], pair[third])
            active_doubles[idx] = doubles[idx]
        return active_singles, active_doubles

    def _get_adc0_ham(self):
        """Build one orbital-energy diagonal per k point in the pair space.

        IP selects occupied energies and applies its removal sign when
        constructing the action and preconditioner. EA selects virtual
        energies. The returned blocks include the same padding as the MOs.
        """
        energies, _ = self._pair_and_spectator(self.e_occ, self.e_vir)
        blocks = np.zeros((self.nkpts, self.n_singles, self.n_singles),
                          dtype=self.padded_coeff.dtype)
        indices = np.arange(self.n_singles)
        blocks[:, indices, indices] = energies
        return blocks

    def get_imds(self, eris=None, kshift=0):
        r"""Build the charged-sector singles effective-Hamiltonian
        intermediate.

        The zeroth-order matrix is diagonal in the canonical orbital energies.
        Ground-state doubles and integral contractions add second-order terms,
        plus third-order terms for ADC(3). ADC(2)-x retains ADC(2)'s singles
        intermediate. In the physical ionization matrix, the singles block is
        -M_ij[kshift] for IP and M_ab[kshift] for EA; orbital-energy signs are
        retained in this intermediate.

        Args:
            eris (_ChemistsERIs, optional): Active MO integral container. With
                None, call ao2mo(). Reference t1/t2 must already be available.

            kshift (int): Accepted for the common solver interface. Charged
                intermediates contain all momenta, independent of this value.

        Returns:
            ndarray: Shape (nkpts, nocc, nocc) for IP or (nkpts, nvir, nvir)
            for EA, including the requested perturbative corrections. This is
            the singles intermediate, rather than the complete
            singles-plus-doubles excitation matrix.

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
            >>> with mykradcip.ao2mo() as eris:
            ...     intermediate = mykradcip.get_imds(eris)
            >>> intermediate.shape
            (2, 1, 1)
        """
        if eris is None:
            eris = self.ao2mo()
        # Accumulate charged singles corrections in the orbital-energy block.
        singles_ham = self._get_adc0_ham()
        self._get_adc2_ham(eris, singles_ham)
        if self.method == 'adc(3)':
            self._get_adc3_ham(eris, singles_ham)
        return singles_ham

    def get_diag(self, kshift, imds=None, eris=None):
        """Build the charged Davidson diagonal one spectator k point at a time.

        The singles block uses the sector's pole sign. For doubles, add
        the two hole energies and subtract the particle energy for IP,
        then reverse the sign to report ionization energies. EA adds
        the two particle energies and subtracts the hole energy directly.
        Higher-order doubles interactions enter the matrix action.

        Args:
            kshift (int): Removed or added electron momentum.
            imds (ndarray, optional): All singles blocks from get_imds().
            eris: Integral owner used when building missing singles blocks.

        Returns:
            ndarray: Flat diagonal in Hartree. Inactive padded entries
            receive LARGE_DENOM so they cannot seed low-energy roots.
        """
        if imds is None:
            imds = self.get_imds(eris=eris)
        pair, spectator = self._pair_and_spectator(self.e_occ, self.e_vir)
        sign = self._pole_sign
        dtype = np.result_type(imds, pair, spectator)
        diagonal = np.empty(self.vector_size(), dtype=dtype)
        singles = diagonal[:self.n_singles]
        doubles = diagonal[self.n_singles:].reshape(self.doubles_shape)
        singles[:] = sign * np.diagonal(imds[kshift])
        partners = self.khelper.kconserv[kshift]
        for first in range(self.nkpts):
            second = partners[:, first]
            doubles[first] = (pair[:, None, :, None]
                              + pair[second, None, None, :])
            doubles[first] -= spectator[first, None, :, None, None]
        if sign < 0:
            np.negative(doubles, out=doubles)
        if self.frozen is not None or any(
                coeff.shape[1] != self.nmo for coeff in self.mo_coeff):
            singles[:], doubles[:] = self._mask_frozen(
                singles, doubles, kshift, const=LARGE_DENOM)
        return diagonal

    def matvec(self, kshift, imds=None, eris=None):
        """Bind the singles matrix, integrals and finite-size correction.

        Each sector supplies the tensor contractions and streaming action.
        Select the streaming implementation if the smallest batch exceeds
        the memory budget.

        Args:
            kshift (int): Charged momentum sector.
            imds (ndarray, optional): All singles blocks from get_imds().
            eris: Integral owner kept alive while the action is in use.

        Returns:
            callable: Apply the charged Hamiltonian to a packed trial vector.
        """
        if eris is None:
            eris = self.ao2mo()
        if imds is None:
            imds = self.get_imds(eris=eris)
        madelung = None
        if self.method != 'adc(2)' and self.exxdiv is not None:
            madelung = tools.madelung(self.cell, self.kpts)
        return make_action(self, eris, kshift, imds[kshift], madelung)

    def gen_matvec(self, kshift, imds=None, eris=None):
        r"""Prepare a sector action and Davidson diagonal from shared
        integrals.

        Args:
            kshift (int): Momentum sector.
            imds (ndarray, optional): Singles intermediate; None builds it for
                kshift. Charged intermediates contain all one-particle momenta.
            eris (_ChemistsERIs, optional): Open active integral owner. None
                transforms once, then reuses it for the action and diagonal.

        Returns:
            tuple[callable, ndarray]: Matrix action sigma(r) and flat diagonal,
            each using the same singles intermediate and active orbital layout.
            Keep any supplied integral owner open while using the action.

        Examples:
            After preparing the ground state, use the same integrals to
            form the action and its diagonal::

                action, diagonal = solver.gen_matvec(0, eris=eris)
                sigma = action(trial_vector)
        """
        if eris is None:
            eris = self.ao2mo()
        if imds is None:
            imds = self.get_imds(eris=eris, kshift=kshift)
        return (self.matvec(kshift, imds, eris),
                self.get_diag(kshift, imds, eris))

    def get_trans_moments(self, kshift):
        r"""Assemble the charged transition matrix for every active MO.

        Each row is the effective creation/annihilation-operator vector for
        one MO at kshift. It maps normalized ADC eigenvectors to spectroscopic
        amplitudes as :math:`X=T U`; this T does not yet contain a root axis.

        Args:
            kshift (int): Charged momentum sector and orbital k point.

        Returns:
            ndarray: Complex matrix of shape (nmo, vector_size()). MO rows use
            padded active occupied-then-virtual ordering. Perturbative terms
            follow method and approx_trans_moments.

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
            >>> mykradcip.get_trans_moments(0).shape
            (2, 5)
        """
        nmo = self.nmo
        # Fill rows directly to avoid duplicating a full transition matrix.
        moments = np.empty((nmo, self.vector_size()), dtype=complex)
        for orb in range(nmo):
            moments[orb] = self.get_trans_moments_orbital(orb, kshift)
        return moments

    def _transition_vector(self, kshift, singles, doubles):
        """Apply the charged spin metric to a bare transition row.

        Read both exchange partners from the unmodified doubles tensor.
        Overwriting one partner before reading the other makes the result
        depend on the traversal order of the mesh.
        """
        row = np.empty(self.vector_size(), dtype=doubles.dtype)
        row[:self.n_singles] = singles
        output = row[self.n_singles:].reshape(self.doubles_shape)
        partners = self.khelper.kconserv[kshift]
        for first, second in np.ndindex(doubles.shape[:2]):
            partner = partners[second, first]
            output[first, second] = (
                2 * doubles[first, second]
                - doubles[first, partner].swapaxes(1, 2))
        return row

    def _metric_overlap(self, kshift, left, right):
        """Contract the charged metric without a dense exchange matrix.

        IP stores (ka, kj, a, j, k) and EA stores (ki, ka, i, a, b).
        In both layouts the second mesh index and final two orbital
        indices identify the pair to exchange. The sector fixes its
        partner momentum, so only one orbital block is needed at a time.
        """
        split = self.n_singles
        overlap = np.vdot(left[:split], right[:split])
        bra = left[split:].reshape(self.doubles_shape)
        ket = right[split:].reshape(self.doubles_shape)
        partners = self.khelper.kconserv[kshift]
        for first, second in np.ndindex(bra.shape[:2]):
            partner = partners[second, first]
            block = bra[first, second]
            exchanged = ket[first, partner].swapaxes(1, 2)
            overlap += 2 * np.vdot(block, ket[first, second])
            overlap -= np.vdot(block, exchanged)
        return overlap

    def renormalize_eigenvectors(self, kshift, U, nroots=None):
        r"""Normalize charged eigenvectors in the spin-adapted ADC metric.

        The metric is :math:`U_1^\dagger U_1+2U_2^\dagger U_2
        -U_2^\dagger P U_2`, where P exchanges the two
        holes (IP) or particles (EA), including their k indices.

        Args:
            kshift (int): Momentum sector fixing the exchange partner.
            U (ndarray): Writable floating or complex eigenvectors of shape
                (vector_size(), nroots). Columns must have nonzero metric norm.
                This routine scales U in place.
            nroots (int): Number of roots; must match the column count.

        Returns:
            ndarray: Normalized columns reshaped to (vector_size(), nroots).
            The result shares the mutated input data.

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
            >>> vectors = np.zeros((mykradcip.vector_size(), 1), dtype=complex)
            >>> vectors[0, 0] = 2
            >>> normalized = mykradcip.renormalize_eigenvectors(0, vectors, 1)
            >>> float(abs(normalized[0, 0]))
            1.0
        """
        return self._normalize_columns(kshift, U, nroots)

    def _resolve_degeneracy(self, kshift, energies, vectors, amplitudes):
        """Choose metric-orthonormal roots ordered by decreasing strength.

        Davidson can return nonorthogonal right eigenvectors inside a
        degenerate eigenspace. Diagonalize the transition overlap in the
        small root space using the charged metric as its Gram matrix.
        This fixes a reproducible strength convention within a complete
        multiplet. Rotate both the states and their transition amplitudes.
        """
        if energies is None:
            return
        energies = np.asarray(energies)
        if energies.shape != (vectors.shape[1],):
            raise ValueError('Expected one energy per root.')
        # Only rotate numerical degeneracies, never use the much looser
        # Davidson convergence threshold to merge nearby physical poles.
        start = 0
        while start < len(energies):
            stop = start + 1
            while (stop < len(energies) and
                   abs(energies[stop] - energies[start]) <= 1e-10):
                stop += 1
            if stop - start > 1:
                roots = vectors[:, start:stop]
                poles = amplitudes[:, start:stop]
                gram = np.array([
                    [self._metric_overlap(kshift, u, v) for v in roots.T]
                    for u in roots.T])
                _, rotation = eigh(poles.conj().T @ poles, gram)
                rotation = rotation[:, ::-1]
                roots[:] = roots @ rotation
                poles[:] = poles @ rotation
            start = stop

    def _root_properties(self, kshift, U, nroots, energies):
        """Project normalized charged roots onto transition orbitals.

        Args:
            kshift (int): Momentum of the removed or attached electron.
            U (ndarray): Writable root columns, normalized here in place.
            nroots (int): Number of columns in U.
            energies: Optional pole energies in Hartree. Equal-energy
                columns are resolved in the charged metric when supplied.

        Returns:
            tuple: Spin-summed pole strengths P of shape (nroots,) and
            spectroscopic amplitudes X of shape (nmo, nroots). The factor
            of two counts equivalent spin channels of the restricted
            reference.

        References:
            Banerjee and Sokolov (2022), doi:10.1021/acs.jctc.2c00565,
            Eqs. (4)-(8). U holds the columns called Y in the paper.
        """
        T = self.get_trans_moments(kshift)
        X = T @ self.renormalize_eigenvectors(kshift, U, nroots)
        self._resolve_degeneracy(kshift, energies, U, X)
        return 2.0 * einsum('pi,pi->i', X.conj(), X).real, X

    def _shared_imds(self, eris):
        """Build the singles intermediate shared by all charged k sectors.

        Args:
            eris: MO integrals for the active restricted reference.

        Returns:
            ndarray: All 1h-1h (IP) or 1p-1p (EA) blocks indexed by external
            momentum. Each sector selects its own block before iteration.
        """
        return self.get_imds(eris)

    def _transition_shape(self, nroots):
        """Return the orbital-by-root shape of the charged amplitudes."""
        return (self.nmo, nroots)

    def _prepare_root_vectors(self, kshift, roots):
        """Expose writable columns so saved roots match their pole strengths.

        Without properties, keep the original Davidson vectors. With
        properties, preserve the normalized basis chosen for degenerate
        roots in both the stored vectors and spectroscopic amplitudes.
        """
        return roots.T if self.compute_properties else None
