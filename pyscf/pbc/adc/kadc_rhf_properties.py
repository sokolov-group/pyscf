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

"""Restricted ADC reference densities and shared IP/EA properties."""

import numpy as np
from scipy.linalg import eigh

from pyscf.lib import logger
from pyscf.pbc.adc.kadc_rhf_lib import einsum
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
                         R1=None, add_mixed=None):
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
            add_mixed(ov, ki, kshift, L2, R1, direct)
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
    self._add_state_density(rdm1, kshift, L1, L2, R1, R2, if_ss)
    rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)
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

    start = logger.process_clock(), logger.perf_counter()
    densities = []
    for kshift, selected in zip(K_idx, root):
        if len(selected) == 0 or any(
                not isinstance(i, (int, np.integer))
                or not 0 <= i < self.U.shape[1] for i in selected):
            raise ValueError(
                'Root lists must contain valid saved root indices.')
        # Normalize each k point once, leaving the saved roots unchanged.
        U = self.U[kptlist.index(kshift)].T.copy()
        self.renormalize_eigenvectors(kshift, U, U.shape[1])
        densities.append(np.stack([
            self.make_rdm1_eigenvectors(U[:, i], U[:, i], kshift, if_ss)
            for i in selected]))
    logger.timer_debug1(self, 'completed OPDM calculation', *start)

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


def add_ip_density(adc, rdm1, kshift, L1, L2, R1, R2, if_ss):
    """Accumulate the IP density from 1h and 2h1p amplitudes."""
    nkpts, nocc = adc.nkpts, adc.nocc
    occ_list = range(nocc)
    kconserv = adc.khelper.kconserv
    t2_1 = adc.t2[0]

    # In amplitude subscripts s denotes the fixed external momentum.
    kj, ka = np.indices((nkpts, nkpts))
    kb = kconserv[kshift, ka, kj]
    t2_1_sja = t2_1[kshift]
    t2_1_sjb = t2_1_sja[kj, kb]
    t2_1_ijs = t2_1[:, :, kshift]
    t2_1_isa = t2_1[:, kshift]
    t2_1_isb = t2_1_isa[kj, kb]

    # Align the exchanged holes of the left and right IP vectors.
    ka, ki = np.indices((nkpts, nkpts))
    kj = kconserv[kshift, ki, ka]
    R2_aji = R2[ka, kj]
    L2_aji = L2[ka, kj]
    kj, ki = np.indices((nkpts, nkpts))
    ka = kconserv[ki, kshift, kj]
    L2_jia = L2[ka, ki]

    # Occupied-occupied density block.
    rdm1[:, occ_list, occ_list] += 2 * einsum('m,m->', L1, R1)
    rdm1[kshift, :nocc, :nocc] -= einsum('i,j->ij', L1, R1)
    rdm1[:, occ_list, occ_list] += 4 * einsum('kKaij,kKaij->', L2, R2)
    rdm1[:, occ_list, occ_list] -= 2 * einsum('kKaij,kKaji->', L2, R2_aji)
    rdm1[:, :nocc, :nocc] -= 2 * einsum('kKaJi,kKaIi->KIJ', L2, R2)
    rdm1[:, :nocc, :nocc] += einsum('kKaJi,kKaiI->KIJ', L2, R2_aji)
    rdm1[:, :nocc, :nocc] += einsum('kKaiJ,kKaIi->KIJ', L2_aji, R2)
    rdm1[:, :nocc, :nocc] -= 2 * einsum('kKaiJ,kKaiI->KIJ', L2_aji, R2_aji)
    rdm1[kshift, :nocc, :nocc] += einsum(
        'J,i,kKIjab,kKijab->IJ',
        L1, R1, t2_1_sja, t2_1_sja.conj())
    rdm1[kshift, :nocc, :nocc] -= 0.5 * einsum(
        'J,i,kKIjab,kKijba->IJ',
        L1, R1, t2_1_sja, t2_1_sjb.conj())
    rdm1[kshift, :nocc, :nocc] += einsum(
        'i,I,kKijab,kKJjab->IJ',
        L1, R1, t2_1_sja, t2_1_sja.conj())
    rdm1[kshift, :nocc, :nocc] -= 0.5 * einsum(
        'i,I,kKijab,kKJjba->IJ',
        L1, R1, t2_1_sja, t2_1_sjb.conj())
    rdm1[:, :nocc, :nocc] += 2 * einsum(
        'i,j,KkIiab,KkJjab->KIJ',
        L1, R1, t2_1_isa, t2_1_isa.conj())
    rdm1[:, :nocc, :nocc] -= einsum(
        'i,j,KkIiab,KkJjba->KIJ',
        L1, R1, t2_1_isa, t2_1_isb.conj())

    # Virtual-virtual density block.
    rdm1[:, nocc:, nocc:] += 2 * einsum('KkAij,KkBij->KAB', L2, R2)
    rdm1[:, nocc:, nocc:] -= einsum('KkAij,KkBji->KAB', L2, R2_aji)
    rdm1[:, nocc:, nocc:] -= 2 * einsum(
        'i,m,kKijBa,kKmjAa->KAB',
        L1, R1, t2_1_sja, t2_1_sja.conj())
    rdm1[:, nocc:, nocc:] += einsum(
        'i,m,kKijBa,kKmjaA->KAB',
        L1, R1, t2_1_sja, t2_1_sjb.conj())
    rdm1[:, nocc:, nocc:] += einsum(
        'i,m,kKijaB,kKmjAa->KAB',
        L1, R1, t2_1_sjb, t2_1_sja.conj())
    rdm1[:, nocc:, nocc:] -= 2 * einsum(
        'i,m,kKijaB,kKmjaA->KAB',
        L1, R1, t2_1_sjb, t2_1_sjb.conj())

    # Occupied-virtual density block.
    rdm1[kshift, :nocc, nocc:] += einsum(
        'kKaij,I,KkijAa->IA',
        L2_jia, R1, t2_1_ijs)
    rdm1[:, :nocc, nocc:] += 2 * einsum('i,KKAIi->KIA', L1, R2)
    rdm1[:, :nocc, nocc:] -= einsum(
        'i,KAiI->KIA',
        L1, R2[:, kshift, :, :, :])

    # Add the common doubles trace before the exchanged pair terms.
    weight = np.dot(L1, R1)
    if if_ss:
        rdm1[:, :nocc, :nocc] += np.eye(nocc)
        weight += 1
    t2_exchanged = _add_doubles_density(
        adc, rdm1, kshift=kshift, weight=weight, L2=L2, R1=R1,
        add_mixed=_add_ip_mixed_density)
    rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
        'kKaij,I,KkijaA->IA',
        L2_jia, R1, t2_exchanged)

    if not adc.approx_trans_moments or adc.method == 'adc(3)':
        singles = adc.t1[0]
        rdm1[kshift, :nocc, nocc:] -= einsum(
            'i,I,iA->IA', L1, R1, singles[kshift])
        rdm1[:, :nocc, nocc:] += 2 * weight * singles


def _add_ip_mixed_density(ov, ki, kshift, L2, R1, direct):
    """Accumulate IP occupied-virtual terms for one hole momentum."""
    L2_asj = L2[:, kshift]
    ov[ki] -= 2 * einsum(
        'kaij,i,kIjAa->IA',
        L2_asj, R1, direct[:, ki])
    ov[ki] += einsum('kaij,i,kkIjaA->IA', L2_asj, R1, direct)
    ov[ki] += 4 * einsum(
        'kkaij,j,kIiAa->IA',
        L2, R1, direct[:, ki])
    ov[ki] -= 2 * einsum('kkaij,j,kkIiaA->IA', L2, R1, direct)


def add_ea_density(adc, rdm1, kshift, L1, L2, R1, R2, if_ss):
    """Accumulate the EA density from 1p and 2p1h amplitudes."""
    nkpts, nocc = adc.nkpts, adc.nocc
    occ_list = range(nocc)
    kconserv = adc.khelper.kconserv
    t2_1 = adc.t2[0]

    # In amplitude subscripts s denotes the fixed external momentum.
    kj, ka = np.indices((nkpts, nkpts))
    kb = kconserv[kshift, ka, kj]
    t2_1_sja = t2_1[kshift]
    t2_1_sjb = t2_1_sja[kj, kb]
    t2_1_ijs = t2_1[:, :, kshift]

    # Align the exchanged particles of the left and right EA vectors.
    ki, ka = np.indices((nkpts, nkpts))
    kb = kconserv[kshift, ka, ki]
    R2_iba = R2[ki, kb]
    L2_iba = L2[ki, kb]
    R2_isb = R2[:, kshift]
    L2_isb = L2[:, kshift]

    # Occupied-occupied density block.
    rdm1[:, occ_list, occ_list] += 2 * einsum('m,m->', L1, R1)
    rdm1[:, :nocc, :nocc] -= 2 * einsum('KkJab,KkIab->KIJ', L2, R2)
    rdm1[:, :nocc, :nocc] += einsum('KkJab,KkIba->KIJ', L2, R2_iba)
    rdm1[:, occ_list, occ_list] += 4 * einsum('Kkiab,Kkiab->', L2, R2)
    rdm1[:, occ_list, occ_list] -= 2 * einsum('Kkiab,Kkiba->', L2, R2_iba)
    rdm1[:, :nocc, :nocc] += 2 * einsum(
        'a,b,KkIiac,KkJibc->KIJ',
        L1, R1, t2_1_ijs, t2_1_ijs.conj())

    # Virtual-virtual density block.
    rdm1[kshift, nocc:, nocc:] += einsum('A,B->AB', L1, R1)
    rdm1[:, nocc:, nocc:] += 2 * einsum('kKiAa,kKiBa->KAB', L2, R2)
    rdm1[:, nocc:, nocc:] -= einsum('kKiAa,kKiaB->KAB', L2, R2_iba)
    rdm1[:, nocc:, nocc:] -= einsum('kKiaA,kKiBa->KAB', L2_iba, R2)
    rdm1[:, nocc:, nocc:] += 2 * einsum('kKiaA,kKiaB->KAB', L2_iba, R2_iba)
    rdm1[kshift, nocc:, nocc:] -= einsum(
        'A,a,kKijBb,kKijab->AB',
        L1, R1, t2_1_ijs, t2_1_ijs.conj())
    rdm1[kshift, nocc:, nocc:] -= einsum(
        'a,B,kKijab,kKijAb->AB',
        L1, R1, t2_1_ijs, t2_1_ijs.conj())

    # Occupied-virtual density block.
    rdm1[:, :nocc, nocc:] -= einsum('a,KKIAa->KIA', L1, R2)
    rdm1[:, :nocc, nocc:] += 2 * einsum('a,KIaA->KIA', L1, R2_isb)
    rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
        'kKiab,A,kKIiab->IA',
        L2, R1, t2_1_sja)
    rdm1[kshift, :nocc, nocc:] += einsum(
        'kKiab,A,kKIiba->IA',
        L2, R1, t2_1_sjb)
    rdm1[:, :nocc, nocc:] += einsum(
        'kiab,b,KkIiaA->KIA',
        L2_isb, R1, t2_1_ijs)

    # Add the common doubles trace before the exchanged pair terms.
    weight = np.dot(L1, R1)
    if if_ss:
        rdm1[:, :nocc, :nocc] += np.eye(nocc)
        weight += 1
    t2_exchanged = _add_doubles_density(
        adc, rdm1, kshift=kshift, weight=weight, L2=L2, R1=R1,
        add_mixed=_add_ea_mixed_density)
    ki, ka = np.indices((nkpts, nkpts))
    kj = adc.khelper.kconserv[kshift, ki, ka]
    t2_1_ijas = t2_exchanged[ki, kj]
    t2_1_ijsa = t2_1_ijs[ki, kj]
    # Occupied-occupied density block.
    rdm1[:, :nocc, :nocc] -= einsum(
        'a,b,KkIiac,KkJicb->KIJ',
        L1, R1, t2_1_ijs, t2_exchanged.conj())
    rdm1[:, :nocc, :nocc] -= einsum(
        'a,b,KkIica,KkJibc->KIJ',
        L1, R1, t2_exchanged, t2_1_ijs.conj())
    rdm1[:, :nocc, :nocc] += 2 * einsum(
        'a,b,KkIica,KkJicb->KIJ',
        L1, R1, t2_exchanged, t2_exchanged.conj())
    # Virtual-virtual density block.
    rdm1[kshift, nocc:, nocc:] += 0.5 * einsum(
        'A,a,kKijBb,kKijba->AB',
        L1, R1, t2_1_ijs, t2_exchanged.conj())
    rdm1[kshift, nocc:, nocc:] += 0.5 * einsum(
        'a,B,kKijab,kKijbA->AB',
        L1, R1, t2_1_ijs, t2_exchanged.conj())
    rdm1[:, nocc:, nocc:] -= 2 * einsum(
        'a,b,kKijBa,kKijAb->KAB',
        L1, R1, t2_1_ijas, t2_1_ijas.conj())
    rdm1[:, nocc:, nocc:] += einsum(
        'a,b,kKijBa,kKijbA->KAB',
        L1, R1, t2_1_ijas, t2_1_ijsa.conj())

    if not adc.approx_trans_moments or adc.method == 'adc(3)':
        singles = adc.t1[0]
        rdm1[kshift, :nocc, nocc:] -= einsum(
            'a,A,Ia->IA', L1, R1, singles[kshift])
        rdm1[:, :nocc, nocc:] += 2 * weight * singles


def _add_ea_mixed_density(ov, ki, kshift, L2, R1, direct):
    """Accumulate EA occupied-virtual terms for one hole momentum."""
    L2_isb = L2[:, kshift]
    ov[ki] += 4 * einsum(
        'kiab,a,kIiAb->IA',
        L2_isb, R1, direct[:, ki])
    ov[ki] -= 2 * einsum('kiab,a,kkIibA->IA', L2_isb, R1, direct)
    ov[ki] -= 2 * einsum(
        'kiab,b,kIiAa->IA',
        L2_isb, R1, direct[:, ki])


# Transition properties shared by IP and EA


def charged_transition_moments(adc, kshift):
    """Assemble the IP/EA transition matrix, one row per active MO."""
    nmo = adc.nmo
    # Fill rows directly to avoid duplicating a full transition matrix.
    moments = np.empty((nmo, adc.vector_size()), dtype=complex)
    for orb in range(nmo):
        moments[orb] = adc.get_trans_moments_orbital(orb, kshift)
    return moments


def charged_properties(adc, kshift, U, nroots=None, *, energies=None):
    """Project normalized IP/EA roots onto transition orbitals.

    U holds the root columns. P includes both spin channels.
    See Banerjee and Sokolov (2022), DOI 10.1021/acs.jctc.2c00565,
    Eqs. (4)–(8).
    """
    if nroots is None:
        nroots = adc.nroots
    if U.shape != (adc.vector_size(), nroots):
        raise ValueError('U must have shape (vector_size(), nroots).')
    T = adc.get_trans_moments(kshift)
    adc.renormalize_eigenvectors(kshift, U, nroots)
    X = T @ U
    _resolve_degenerate_poles(adc, kshift, energies, U, X)
    return 2.0 * einsum('pi,pi->i', X.conj(), X).real, X


def _resolve_degenerate_poles(adc, kshift, energies, vectors, amplitudes):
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
                [adc._metric_overlap(kshift, u, v) for v in roots.T]
                for u in roots.T])
            _, rotation = eigh(poles.conj().T @ poles, gram)
            rotation = rotation[:, ::-1]
            roots[:] = roots @ rotation
            poles[:] = poles @ rotation
        start = stop


@property
def charged_transition_axes(self):
    """Return the orbital-by-root axes of the charged amplitudes."""
    return (self.nmo, None)


def charged_root_columns(self, kshift, roots):
    """Expose writable IP/EA roots when computing properties."""
    return roots.T if self.compute_properties else None
