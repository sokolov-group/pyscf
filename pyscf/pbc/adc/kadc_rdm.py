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

"""Reference and state one-particle densities for periodic ADC."""

import numpy as np

from pyscf.lib import logger
from pyscf.pbc.adc.kadc_tensor import einsum
from pyscf.pbc.mp.kmp2 import get_frozen_mask, padded_mo_coeff, padding_k_idx


def make_ref_rdm1(adc, with_frozen=True, ao_repr=False):
    r"""Build the spin-summed reference one-particle density matrix.

    The MO density :math:`D_{pq}(k) = \sum_\sigma
    \langle a^\dagger_{qk\sigma} a_{pk\sigma}\rangle` includes corrections
    through second order for ADC(2)/ADC(2)-x and third order for ADC(3).
    Occupied-virtual terms follow approx_trans_moments. The average trace
    over the k mesh gives the active electron count before frozen occupied
    orbitals are restored. In the AO basis, :math:`D^{AO}=C D^{MO} C^\dagger`.

    Args:
        adc (KRADCBase): Reference with previously computed t1 and t2.
        with_frozen (bool): Restore frozen occupied/virtual orbitals to the
            MO density. Frozen occupied diagonal entries are two.
        ao_repr (bool): Transform to the AO basis; otherwise return the MO
            density, including active-space padding when with_frozen=False.

    Returns:
        ndarray: Complex Hermitian density with shape (nkpts, norb, norb).
        norb is nao in the AO basis, the full MO count when frozen orbitals
        are restored, or the padded active MO count otherwise.

    Examples:
        Create the two-k-point helium reference below; lattice vectors
        are in Angstrom and energies are in Hartree:

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCBase
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcbase = KRADCBase(kmf).run(0)
        >>> density = mykradcbase.make_ref_rdm1()
        >>> density.shape
        (2, 2, 2)
        >>> round(float(np.trace(density, axis1=1, axis2=2).real.mean()), 6)
        2.0
        >>> mykradcbase.make_ref_rdm1(ao_repr=True).shape
        (2, 2, 2)
    """

    nkpts, nocc, nmo = adc.nkpts, adc.nocc, adc.nmo
    rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
    rdm1[:, :nocc, :nocc] = np.eye(nocc)
    _add_doubles_density(adc, rdm1)

    if not adc.approx_trans_moments or adc.method == 'adc(3)':
        rdm1[:, :nocc, nocc:] += adc.t1[0]
    if adc.method == 'adc(3)':
        _add_third_order_density(adc, rdm1)

    rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)

    # Combine each half-density with its adjoint for the spin sum.
    for ki in range(nkpts):
        rdm1[ki] += rdm1[ki].conj().T

    # Embed the active density in the original MO space at each k point.
    if with_frozen and adc.frozen is not None:
        nmo = max(mo_occ_k.size for mo_occ_k in adc.mo_occ)
        nocc = np.count_nonzero(adc.mo_occ[0] > 0)
        mask = get_frozen_mask(adc)
        dm = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
        occ_idx = np.arange(nocc)
        k_idx = np.arange(nkpts)
        p_k_idx = padding_k_idx(adc, kind='joint')
        dm[k_idx[:, None], occ_idx, occ_idx] = 2
        for k in k_idx:
            moidx = np.where(mask[k])[0]
            active = p_k_idx[k]
            dm[k][np.ix_(moidx, moidx)] = rdm1[k][np.ix_(active, active)]
        rdm1 = dm

    if ao_repr:
        if with_frozen and adc.frozen is not None:
            mo = [np.pad(c, ((0, 0), (0, nmo - c.shape[1])))
                  for c in map(np.asarray, adc.mo_coeff)]
        else:
            mo = padded_mo_coeff(adc, adc.mo_coeff)
        # AO and active MO dimensions may differ after freezing or FNO.
        rdm1 = np.asarray([
            einsum('pI,IJ,qJ->pq', c, rdm1[k], c.conj())
            for k, c in enumerate(mo)])

    return rdm1


def _add_third_order_density(adc, rdm1):
    """Mix first-order doubles with second-order singles and doubles."""
    nkpts, nocc = adc.nkpts, adc.nocc
    t1_2 = adc.t1[0]
    t2_1, t2_2 = adc.t2[:2]
    for ki in range(nkpts):
        for kj in range(nkpts):
            for ka in range(nkpts):
                kb = adc.khelper.kconserv[ki, ka, kj]
                # Index all momentum axes at once for disk-backed doubles.
                first = t2_1[ki, kj, ka]
                second = t2_2[ki, kj, ka]
                exchange = second if ka == kb else t2_2[ki, kj, kb]
                # Contract first- and second-order doubles over virtual
                # pairs.
                rdm1[ki, :nocc, :nocc] -= 2 * einsum(
                    'Iiab,Jiab->IJ',
                    first, second.conj())
                rdm1[ki, :nocc, :nocc] += einsum(
                    'Iiab,Jiba->IJ',
                    first, exchange.conj())
                rdm1[ki, :nocc, :nocc] -= 2 * einsum(
                    'Jiab,Iiab->IJ',
                    first.conj(), second)
                rdm1[ki, :nocc, :nocc] += einsum(
                    'Jiab,Iiba->IJ',
                    first.conj(), exchange)
                # Trace the same amplitude products over occupied pairs.
                rdm1[ka, nocc:, nocc:] += 2 * einsum(
                    'ijBa,ijAa->AB',
                    first, second.conj())
                rdm1[ka, nocc:, nocc:] -= einsum(
                    'ijBa,ijaA->AB',
                    first, exchange.conj())
                rdm1[ka, nocc:, nocc:] += 2 * einsum(
                    'ijAa,ijBa->AB',
                    first.conj(), second)
                rdm1[ka, nocc:, nocc:] -= einsum(
                    'ijAa,ijaB->AB',
                    first.conj(), exchange)
                del first, second, exchange

            ka = ki
            kb = kj
            # Mix doubles and singles in the occupied-virtual block.
            rdm1[ki, :nocc, nocc:] += einsum(
                'IiAa,ia->IA',
                t2_1[ki, kj, ka], t1_2[kj].conj())
            rdm1[ki, :nocc, nocc:] -= 0.5 * einsum(
                'IiaA,ia->IA',
                t2_1[ki, kj, kb], t1_2[kj].conj())


def _add_doubles_density(adc, rdm1, *, kshift=None, weight=1, L2=None,
                         R1=None):
    """Trace first-order doubles once per occupied momentum.

    The reference uses a half-density and adds its adjoint later.
    Charged densities use both spins here and also require mixed
    left-doubles/right-singles terms. Save only the exchanged slice
    at the external momentum for the final sector contractions.
    """
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    charged = kshift is not None
    spin = 2 if charged else 1
    t2_1 = adc.t2[0]
    oo = np.zeros((nkpts, nocc, nocc), dtype=rdm1.dtype)
    vv = np.zeros((nkpts, nvir, nvir), dtype=rdm1.dtype)
    exchanged = None
    if charged:
        ov = np.zeros((nkpts, nocc, nvir), dtype=rdm1.dtype)
        exchanged = np.empty(t2_1.shape[1:], dtype=t2_1.dtype)

    kj, ka = np.indices((nkpts, nkpts))
    for ki in range(nkpts):
        kb = adc.khelper.kconserv[ki, ka, kj]
        direct = np.asarray(t2_1[ki])
        exchange = direct[kj, kb]
        oo[ki] -= 2 * spin * einsum(
            'KkIiab,KkJiab->IJ', direct, direct.conj())
        oo[ki] += spin * einsum(
            'KkIiab,KkJiba->IJ', direct, exchange.conj())
        vv += 2 * spin * einsum(
            'kKijBa,kKijAa->KAB', direct, direct.conj())
        vv -= spin * einsum(
            'kKijBa,kKijaA->KAB', direct, exchange.conj())
        if charged:
            exchanged[ki] = exchange[:, kshift]
            adc._density.add_mixed_block(ov, ki, kshift, L2, R1, direct)
        del direct, exchange

    if charged:
        oo *= weight
        vv *= weight
        rdm1[:, :nocc, nocc:] += ov
    rdm1[:, :nocc, :nocc] += oo
    rdm1[:, nocc:, nocc:] += vv
    return exchanged


def make_rdm1_eigenvectors(self, L, R, kshift, if_ss):
    r"""Contract left/right charged vectors into an active MO density.

    The blocked contractions retain three independent ground-amplitude
    k axes and the sector-conserving doubles layout. Occupied-virtual
    ground-state terms follow approx_trans_moments and the ADC order.

    Args:
        L, R (array_like): Metric-normalized state vectors of length
            vector_size(). Each is copied; L is conjugated internally.
            For an ordinary state density, pass the same ket vector twice.
        kshift (int): Charged momentum sector.
        if_ss (bool): Add the reference-density contribution used in
            state-specific FNO generation; False gives the charged density.

    Returns:
        ndarray: Complex active MO density of shape (nkpts, nmo, nmo).
        The routine neither restores frozen orbitals nor transforms to AOs.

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
        >>> ket = mykradcip.renormalize_eigenvectors(
        ...     0, mykradcip.U[0].T.copy(), 1)
        >>> density = mykradcip.make_rdm1_eigenvectors(
        ...     ket[:, 0], ket[:, 0], 0, False)
        >>> density.shape
        (2, 2, 2)
    """
    nocc, nmo = self.nocc, self.nmo
    split = self.n_singles
    shape = self.doubles_shape
    left = np.array(L).ravel().conj()
    right = np.array(R).ravel()
    L1, L2 = left[:split], left[split:].reshape(shape)
    R1, R2 = right[:split], right[split:].reshape(shape)

    rdm1 = np.zeros((self.nkpts, nmo, nmo), dtype=np.complex128)
    # IP retains the reordered left doubles, EA a fixed amplitude slice.
    partner = self._density.add_vector_terms(
        self, rdm1, kshift, L1, L2, R1, R2)
    weight = np.dot(L1, R1)
    if if_ss:
        rdm1[:, :nocc, :nocc] += np.eye(nocc)
        weight += 1

    exchanged = _add_doubles_density(
        self, rdm1, kshift=kshift, weight=weight, L2=L2, R1=R1)
    self._density.add_exchange_terms(
        self, rdm1, kshift, L1, R1, partner, exchanged)
    if not self.approx_trans_moments or self.method == 'adc(3)':
        # Each sector contracts the fixed orbital with its own index order.
        singles = self.t1[0]
        rdm1[kshift, :nocc, nocc:] -= einsum(
            self._density.SINGLES_EQUATION, L1, R1, singles[kshift])
        rdm1[:, :nocc, nocc:] += 2 * weight * singles
    rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)
    return rdm1


def _make_rdm1(self, root=None, kptlist=None, K_idx=None, if_ss=False):
    r"""Build active-space one-particle densities for saved charged roots.

    Copy and metric-normalize the saved eigenvectors before contracting
    them. Use make_rdm1() to restore frozen MOs or transform
    these active MO densities to the AO basis.

    Args:
        root (sequence[sequence[int]]): Root indices for each requested
            sector. Although the signature allows None, callers must
            provide the index lists; the driver prepares defaults.
        kptlist (sequence[int]): Sectors in the order used by saved U.
        K_idx (sequence[int]): Sectors to return, in the requested order.
            kptlist and K_idx must be supplied to this low-level method.
        if_ss (bool): Add an extra reference-density contribution for the
            state-specific/state-averaged FNO construction.

    Returns:
        list[ndarray]: One entry per requested sector, each with shape
        (number_of_requested_roots, nkpts, nmo, nmo). The MO axes retain
        active padding. No frozen-orbital restoration is performed here.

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
        >>> densities = mykradcip._make_rdm1([[0]], [0], [0])
        >>> np.shape(densities)
        (1, 1, 2, 2, 2)
        >>> round(float(
        ...     np.trace(densities[0][0], axis1=1, axis2=2).real.mean()
        ... ), 6)
        1.5
    """
    cput0 = (logger.process_clock(), logger.perf_counter())
    log = logger.Logger(self.stdout, self.verbose)

    rdm1 = []

    # Normalize each sector once before contracting the selected roots.
    for kpt, kshift in enumerate(K_idx):
        k = kptlist.index(kshift)
        U = np.array(self.U[k]).T.copy()
        U = self.renormalize_eigenvectors(kshift, U, self.U.shape[1])
        rdm1_k = []
        for i in root[kpt]:
            vector = U[:, i]
            density = self.make_rdm1_eigenvectors(
                vector, vector, kshift, if_ss)
            rdm1_k.append(density)
        rdm1_k = np.stack(rdm1_k, axis=0)
        rdm1.append(rdm1_k)
    cput0 = log.timer_debug1('completed OPDM calculation', *cput0)
    return rdm1


def make_rdm1(self, kptlist=None, root=None, K_idx=None,
              with_frozen=True, ao_repr=False, if_ss=False):
    r"""Build charged-state one-particle densities after an IP/EA run.

    Args:
        kptlist (sequence[int], optional): Momentum sectors represented in
            saved U, in their original order. None uses the last kernel
            run.
        root (sequence[sequence[int]], optional): Root indices requested
            for each selected sector. With None, include all roots.
        K_idx (sequence[int], optional): Sectors to return; defaults to
            kptlist. Root counts may differ between selected sectors.
        with_frozen (bool): Restore frozen MOs and their occupied density.
        ao_repr (bool): Return AO matrices instead of padded active MO
            matrices (or full MO matrices when frozen MOs are restored).
        if_ss (bool): Add the state-specific FNO contribution. This
            adds one occupied identity and increases the reference
            correlation weight by one. FNO uses the virtual block.

    Returns:
        list[ndarray] or ndarray: Densities with axes (sector, root, k, p,
        q). The final two dimensions are nao in AO representation,
        otherwise the corresponding active/full MO count. Neutral
        transition densities are available separately as X.

    Raises:
        ValueError: Saved roots are missing or the sector or root selection
            is invalid.
        NotImplementedError: State densities require an IP or EA solver.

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
        >>> excitation_results = mykradcip.kernel(1, kptlist=[0])
        >>> density = mykradcip.make_rdm1([0], root=[[0]], K_idx=[0])
        >>> np.shape(density)
        (1, 1, 2, 2, 2)
    """
    if self.U is None:
        raise ValueError('Run kernel() before requesting a state density.')
    # Resolve sector and root indices against the saved Davidson results.
    if kptlist is None:
        kptlist = self._kptlist
    kptlist = list(kptlist)
    K_idx = kptlist if K_idx is None else list(K_idx)
    if root is None:
        root = [list(range(self.U.shape[1])) for kshift in K_idx]
    if len(root) != len(K_idx):
        raise ValueError(
            'Supply one root list per selected momentum sector.')
    if any(kshift not in kptlist for kshift in K_idx):
        raise ValueError('Density sectors must be present in kptlist.')

    def invalid(i):
        return (not isinstance(i, (int, np.integer))
                or not 0 <= i < self.U.shape[1])

    if any(len(roots) == 0 or any(map(invalid, roots)) for roots in root):
        raise ValueError(
            'Root lists must contain valid saved root indices.')
    densities = self._make_rdm1(root, kptlist, K_idx, if_ss)
    # Restore frozen occupations before transforming to the AO basis.
    if with_frozen and self.frozen is not None:
        nmo = max(len(occ) for occ in self.mo_occ)
        mask = get_frozen_mask(self)
        active_indices = padding_k_idx(self, kind='joint')
        restored = []
        for sector_density in densities:
            dm = np.zeros((len(sector_density), self.nkpts, nmo, nmo),
                          dtype=sector_density.dtype)
            for kpt in range(self.nkpts):
                occupied = np.flatnonzero(np.asarray(self.mo_occ[kpt]) > 0)
                dm[:, kpt, occupied, occupied] = 4 if if_ss else 2
                mo_indices = np.flatnonzero(mask[kpt])
                padded = active_indices[kpt]
                dm[:, kpt, mo_indices[:, None], mo_indices] = (
                    sector_density[:, kpt, padded[:, None], padded])
            restored.append(dm)
        densities = restored
        if ao_repr:
            coefficients = np.zeros((self.nkpts,
                                     self.mo_coeff[0].shape[0], nmo),
                                    dtype=np.result_type(*self.mo_coeff))
            for kpt, coeff in enumerate(self.mo_coeff):
                coefficients[kpt, :, :coeff.shape[1]] = coeff
    elif ao_repr:
        coefficients = padded_mo_coeff(self, self.mo_coeff)
    if ao_repr:
        densities = [einsum('kpI,SkIJ,kqJ->Skpq', coefficients, dm,
                            np.asarray(coefficients).conj())
                     for dm in densities]
    # Stack sectors with equal root counts. Ragged selections stay lists.
    if len({len(dm) for dm in densities}) == 1:
        return np.asarray(densities)
    return densities
