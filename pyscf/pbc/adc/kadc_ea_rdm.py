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

"""One-particle density contractions for periodic EA-ADC roots."""

import numpy as np

from pyscf.pbc.adc.lib import einsum


def make_rdm1_eigenvectors_slow(self, L, R, kshift):
    r"""Evaluate the retained explicit-loop charged density expression.

    This reference path exposes the orbital and momentum contractions used
    for the active-space density. Production root calculations use the
    blocked make_rdm1_eigenvectors() implementation instead.

    Args:
        L, R (array_like): Left and right state vectors of length
            vector_size(). L is conjugated internally; supply the original
            ket coefficients, not an already conjugated bra.
        kshift (int): Charged momentum sector.

    Returns:
        ndarray: Complex active MO density of shape (nkpts, nmo, nmo).
        Ground amplitudes must already be present; inputs are copied.
        This legacy path has no additional if_ss reference-density flag.

    Examples:
        For a normalized sector-zero vector ``u``, compute its density
        with ``solver.make_rdm1_eigenvectors_slow(u, u, 0)``.
    """
    L = np.array(L).ravel().conj()
    R = np.array(R).ravel()

    t2_ov = self.t1[0]
    t1_oovv = self.t2[0]

    kconserv = self.khelper.kconserv

    nocc = self.nocc
    nmo = self.nmo
    nvir = nmo - nocc
    nkpts = self.nkpts

    n_singles = nvir
    n_doubles = nkpts * nkpts * nocc * nvir * nvir

    s1 = 0
    f1 = n_singles
    s2 = f1
    f2 = s2 + n_doubles

    rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
    kd_oc = np.identity(nocc)

    L1 = L[s1:f1]
    L2 = L[s2:f2]
    R1 = R[s1:f1]
    R2 = R[s2:f2]

    L2 = L2.reshape(nkpts, nkpts, nocc, nvir, nvir)
    R2 = R2.reshape(nkpts, nkpts, nocc, nvir, nvir)

    # Occupied-occupied density block.
    # 000
    for ki in range(nkpts):
        rdm1[ki][:nocc, :nocc] += 2 * einsum('ij,m,m->ij', kd_oc, L1, R1)
    # 101
    for ka in range(nkpts):
        for ki in range(nkpts):
            kb = kconserv[ki, ka, kshift]
            rdm1[ki][:nocc, :nocc] -= 2 * einsum(
                'Jab,Iab->IJ',
                L2[ki][ka], R2[ki][ka])
            rdm1[ki][:nocc, :nocc] += einsum(
                'Jab,Iba->IJ',
                L2[ki][ka], R2[ki][kb])
    for kj in range(nkpts):
        for ki in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kshift]
                rdm1[kj][:nocc, :nocc] += 4 * einsum(
                    'iab,iab,IJ->IJ',
                    L2[ki][ka], R2[ki][ka], kd_oc)
                rdm1[kj][:nocc, :nocc] -= 2 * einsum(
                    'iab,iba,IJ->IJ',
                    L2[ki][ka], R2[ki][kb], kd_oc)
    # 020
    for kj in range(nkpts):
        for ki in range(nkpts):
            for kb in range(nkpts):
                kc = kconserv[kj, kb, ki]
                rdm1[kj][:nocc, :nocc] -= 4 * einsum(
                    'a,a,Iibc,Jibc->IJ',
                    L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kb].conj()
                )
                rdm1[kj][:nocc, :nocc] += 2 * einsum(
                    'a,a,Iibc,Jicb->IJ',
                    L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kc].conj()
                )
            kb = kshift
            kc = kconserv[kj, kb, ki]
            rdm1[kj][:nocc, :nocc] += 2 * einsum(
                'a,b,Iiac,Jibc->IJ',
                L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kb].conj())
            rdm1[kj][:nocc, :nocc] -= einsum(
                'a,b,Iiac,Jicb->IJ',
                L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kc].conj())
            rdm1[kj][:nocc, :nocc] -= einsum(
                'a,b,Iica,Jibc->IJ',
                L1, R1, t1_oovv[kj][ki][kc], t1_oovv[kj][ki][kb].conj())
            rdm1[kj][:nocc, :nocc] += 2 * einsum(
                'a,b,Iica,Jicb->IJ',
                L1, R1, t1_oovv[kj][ki][kc], t1_oovv[kj][ki][kc].conj())

    # Virtual-virtual density block.
    # 000
    rdm1[kshift][nocc:, nocc:] += einsum('A,B->AB', L1, R1)
    # 101
    for ka in range(nkpts):
        for ki in range(nkpts):
            kb = kconserv[ki, ka, kshift]
            rdm1[kb][nocc:, nocc:] += 2 * einsum(
                'iAa,iBa->AB',
                L2[ki][kb], R2[ki][kb])
            rdm1[kb][nocc:, nocc:] -= einsum(
                'iAa,iaB->AB',
                L2[ki][kb], R2[ki][ka])
            rdm1[kb][nocc:, nocc:] -= einsum(
                'iaA,iBa->AB',
                L2[ki][ka], R2[ki][kb])
            rdm1[kb][nocc:, nocc:] += 2 * einsum(
                'iaA,iaB->AB',
                L2[ki][ka], R2[ki][ka])
    # 020
    for ki in range(nkpts):
        for kj in range(nkpts):
            ka = kshift
            kb = kconserv[ki, ka, kj]
            rdm1[ka][nocc:, nocc:] -= einsum(
                'A,a,ijBb,ijab->AB',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
            rdm1[ka][nocc:, nocc:] += 1 / 2 * einsum(
                'A,a,ijBb,ijba->AB',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())
            rdm1[ka][nocc:, nocc:] -= einsum(
                'a,B,ijab,ijAb->AB',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
            rdm1[ka][nocc:, nocc:] += 1 / 2 * einsum(
                'a,B,ijab,ijbA->AB',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kj]
                rdm1[ka][nocc:, nocc:] += 4 * einsum(
                    'a,a,ijBb,ijAb->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj()
                )
                rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                    'a,a,ijBb,ijbA->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj()
                )
            kb = kshift
            ka = kconserv[ki, kb, kj]
            rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                'a,b,ijBa,ijAb->AB',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
            rdm1[ka][nocc:, nocc:] += einsum(
                'a,b,ijBa,ijbA->AB',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())

    # Occupied-virtual density block.
    # 100
    for ki in range(nkpts):
        rdm1[ki][:nocc, nocc:] -= einsum('a,IAa->IA', L1, R2[ki][ki])
        ka = kshift
        rdm1[ki][:nocc, nocc:] += 2 * einsum('a,IaA->IA', L1, R2[ki][ka])
    # 110
    for ki in range(nkpts):
        for ka in range(nkpts):
            kj = kshift
            kb = kconserv[ki, ka, kj]
            rdm1[kj][:nocc, nocc:] -= 2 * einsum(
                'iab,A,Iiab->IA',
                L2[ki][ka], R1, t1_oovv[kj][ki][ka])
            rdm1[kj][:nocc, nocc:] += einsum(
                'iab,A,Iiba->IA',
                L2[ki][ka], R1, t1_oovv[kj][ki][kb])
        for kj in range(nkpts):
            ka = kshift
            kb = kconserv[kj, kj, ki]
            rdm1[kj][:nocc, nocc:] += 4 * einsum(
                'iab,a,IiAb->IA',
                L2[ki][ka], R1, t1_oovv[kj][ki][kj])
            rdm1[kj][:nocc, nocc:] -= 2 * einsum(
                'iab,a,IibA->IA',
                L2[ki][ka], R1, t1_oovv[kj][ki][kb])
            rdm1[kj][:nocc, nocc:] -= 2 * einsum(
                'iab,b,IiAa->IA',
                L2[ki][ka], R1, t1_oovv[kj][ki][kj])
            rdm1[kj][:nocc, nocc:] += einsum(
                'iab,b,IiaA->IA',
                L2[ki][ka], R1, t1_oovv[kj][ki][ka])

    # Virtual-occupied density block.
    for ki in range(nkpts):
        rdm1[ki][nocc:, :nocc] = rdm1[ki][:nocc, nocc:].conj().T

    if self.approx_trans_moments is False or self.method == "adc(3)":
        ki = kshift
        # Occupied-virtual density block.
        rdm1[ki][:nocc, nocc:] -= einsum('a,A,Ia->IA', L1, R1, t2_ov[ki])
        for kj in range(nkpts):
            rdm1[kj][:nocc, nocc:] += 2 * einsum(
                'a,a,IA->IA',
                L1, R1, t2_ov[kj])
            # Virtual-occupied density block.
            rdm1[kj][nocc:, :nocc] = rdm1[kj][:nocc, nocc:].conj().T

    return rdm1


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
        >>> from pyscf.pbc.adc import kadc_rhf
        >>> from pyscf.pbc.adc.kadc_rhf import KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcea = kadc_rhf.KRADCEA(kmf).run(0)
        >>> excitation_results = mykradcea.kernel(1, kptlist=[0])
        >>> ket = mykradcea.renormalize_eigenvectors(
        ...     0, mykradcea.U[0].T.copy(), 1)
        >>> density = mykradcea.make_rdm1_eigenvectors(
        ...     ket[:, 0], ket[:, 0], 0, False)
        >>> density.shape
        (2, 2, 2)
    """
    L = np.array(L).ravel().conj()
    R = np.array(R).ravel()

    t2_ov = self.t1[0]
    t1_oovv = self.t2[0]

    kconserv = self.khelper.kconserv
    kconserv_s = kconserv[kshift, :, :]

    nocc = self.nocc
    nmo = self.nmo
    nvir = nmo - nocc
    nkpts = self.nkpts
    occ_list = range(nocc)

    # Gather the exchanged virtual momenta of the ground-state doubles.
    t1_oovv_sjb = np.zeros_like(t1_oovv[0])
    t1_oovv_sja = t1_oovv[kshift]
    t1_oovv_ijs = t1_oovv[:, :, kshift, :, :, :]

    kj, ka = np.indices((nkpts, nkpts))
    kb = self.khelper.kconserv[kshift, ka, kj]
    t1_oovv_sjb[kj, ka] = t1_oovv_sja[kj, kb]

    n_singles = nvir
    n_doubles = nkpts * nkpts * nocc * nvir * nvir

    s1 = 0
    f1 = n_singles
    s2 = f1
    f2 = s2 + n_doubles

    rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)

    L1 = L[s1:f1]
    L2 = L[s2:f2]
    R1 = R[s1:f1]
    R2 = R[s2:f2]

    L2 = L2.reshape(nkpts, nkpts, nocc, nvir, nvir)
    R2 = R2.reshape(nkpts, nkpts, nocc, nvir, nvir)
    R2_iba = np.zeros_like(R2)
    L2_iba = np.zeros_like(L2)

    # Align exchanged particle pairs in the EA vectors.
    ka, ki = np.indices((nkpts, nkpts))
    kb = kconserv_s[ka, ki]
    R2_iba[ki, ka] = R2[ki, kb]
    L2_iba[ki, ka] = L2[ki, kb]
    R2_isb = R2[:, kshift, :, :, :]
    L2_isb = L2[:, kshift, :, :, :]
    # Occupied-occupied density block.
    # 000
    rdm1[:, occ_list, occ_list] += 2 * einsum('m,m->', L1, R1)
    # 101
    rdm1[:, :nocc, :nocc] -= 2 * einsum('KkJab,KkIab->KIJ', L2, R2)
    rdm1[:, :nocc, :nocc] += einsum('KkJab,KkIba->KIJ', L2, R2_iba)
    rdm1[:, occ_list, occ_list] += 4 * einsum('Kkiab,Kkiab->', L2, R2)
    rdm1[:, occ_list, occ_list] -= 2 * einsum('Kkiab,Kkiba->', L2, R2_iba)
    # 020
    rdm1[:, :nocc, :nocc] += 2 * einsum(
        'a,b,KkIiac,KkJibc->KIJ',
        L1, R1, t1_oovv_ijs, t1_oovv_ijs.conj())

    # Virtual-virtual density block.
    # 000
    rdm1[kshift, nocc:, nocc:] += einsum('A,B->AB', L1, R1)
    # 101
    rdm1[:, nocc:, nocc:] += 2 * einsum('kKiAa,kKiBa->KAB', L2, R2)
    rdm1[:, nocc:, nocc:] -= einsum('kKiAa,kKiaB->KAB', L2, R2_iba)
    rdm1[:, nocc:, nocc:] -= einsum('kKiaA,kKiBa->KAB', L2_iba, R2)
    rdm1[:, nocc:, nocc:] += 2 * einsum('kKiaA,kKiaB->KAB', L2_iba, R2_iba)
    # 020
    rdm1[kshift, nocc:, nocc:] -= einsum(
        'A,a,kKijBb,kKijab->AB',
        L1, R1, t1_oovv_ijs, t1_oovv_ijs.conj())
    rdm1[kshift, nocc:, nocc:] -= einsum(
        'a,B,kKijab,kKijAb->AB',
        L1, R1, t1_oovv_ijs, t1_oovv_ijs.conj())

    # Occupied-virtual density block.
    # 100
    rdm1[:, :nocc, nocc:] -= einsum('a,KKIAa->KIA', L1, R2)
    rdm1[:, :nocc, nocc:] += 2 * einsum('a,KIaA->KIA', L1, R2_isb)
    # 110
    rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
        'kKiab,A,kKIiab->IA',
        L2, R1, t1_oovv_sja)
    rdm1[kshift, :nocc, nocc:] += einsum(
        'kKiab,A,kKIiba->IA',
        L2, R1, t1_oovv_sjb)
    rdm1[:, :nocc, nocc:] += einsum(
        'kiab,b,KkIiaA->KIA',
        L2_isb, R1, t1_oovv_ijs)

    del (R2_iba)
    del (L2_iba)
    del (R2_isb)
    del (t1_oovv_sjb)
    del (t1_oovv_sja)

    kj, ka = np.indices((nkpts, nkpts))
    idx0 = np.arange(nkpts)[:, None]
    LR = np.dot(L1, R1)
    # Include the reference density when building a state-specific density.
    if if_ss:
        rdm1[:, :nocc, :nocc] += np.identity(nocc)
        LR += 1.
    t1_oovv_ijs_b = np.zeros_like(t1_oovv[0])
    oo = np.zeros((nkpts, nocc, nocc), dtype=np.complex128)
    vv = np.zeros((nkpts, nvir, nvir), dtype=np.complex128)
    ov = np.zeros((nkpts, nocc, nvir), dtype=np.complex128)
    for ki in range(nkpts):
        kb = self.khelper.kconserv[ki, ka, kj]
        t1_oovv_np = np.array(t1_oovv[ki])
        t1_oovv_ijb = t1_oovv_np[idx0, kb]
        t1_oovv_ijs_b[ki] = t1_oovv_ijb[:, kshift].copy()
        # Occupied-occupied density block.
        oo[ki] -= 4 * einsum(
            'KkIibc,KkJibc->IJ',
            t1_oovv_np, t1_oovv_np.conj())
        oo[ki] += 2 * einsum(
            'KkIibc,KkJicb->IJ',
            t1_oovv_np, t1_oovv_ijb.conj())
        # Virtual-virtual density block.
        vv += 4 * einsum(
            'kKijBb,kKijAb->KAB',
            t1_oovv_np, t1_oovv_np.conj())
        vv -= 2 * einsum(
            'kKijBb,kKijbA->KAB',
            t1_oovv_np, t1_oovv_ijb.conj())
        # Occupied-virtual density block.
        ov[ki] += 4 * einsum(
            'kiab,a,kIiAb->IA',
            L2_isb, R1, t1_oovv_np[:, ki])
        ov[ki] -= 2 * einsum('kiab,a,kkIibA->IA', L2_isb, R1, t1_oovv_np)
        ov[ki] -= 2 * einsum(
            'kiab,b,kIiAa->IA',
            L2_isb, R1, t1_oovv_np[:, ki])
        del (t1_oovv_ijb)
        del (t1_oovv_np)

    oo *= LR
    vv *= LR
    rdm1[:, :nocc, :nocc] += oo
    rdm1[:, nocc:, nocc:] += vv
    rdm1[:, :nocc, nocc:] += ov
    del (oo)
    del (vv)
    del (ov)
    del (L2_isb)

    ki, ka = np.indices((nkpts, nkpts))
    kj = kconserv_s[ki, ka]
    t1_oovv_ijas = t1_oovv_ijs_b[idx0, kj]
    t1_oovv_ijsa = t1_oovv_ijs[idx0, kj]
    # Occupied-occupied density block.
    rdm1[:, :nocc, :nocc] -= einsum(
        'a,b,KkIiac,KkJicb->KIJ',
        L1, R1, t1_oovv_ijs, t1_oovv_ijs_b.conj())
    rdm1[:, :nocc, :nocc] -= einsum(
        'a,b,KkIica,KkJibc->KIJ',
        L1, R1, t1_oovv_ijs_b, t1_oovv_ijs.conj())
    rdm1[:, :nocc, :nocc] += 2 * einsum(
        'a,b,KkIica,KkJicb->KIJ',
        L1, R1, t1_oovv_ijs_b, t1_oovv_ijs_b.conj())
    # Virtual-virtual density block.
    rdm1[kshift, nocc:, nocc:] += 1 / 2 * einsum(
        'A,a,kKijBb,kKijba->AB',
        L1, R1, t1_oovv_ijs, t1_oovv_ijs_b.conj())
    rdm1[kshift, nocc:, nocc:] += 1 / 2 * einsum(
        'a,B,kKijab,kKijbA->AB',
        L1, R1, t1_oovv_ijs, t1_oovv_ijs_b.conj())
    rdm1[:, nocc:, nocc:] -= 2 * einsum(
        'a,b,kKijBa,kKijAb->KAB',
        L1, R1, t1_oovv_ijas, t1_oovv_ijas.conj())
    rdm1[:, nocc:, nocc:] += einsum(
        'a,b,kKijBa,kKijbA->KAB',
        L1, R1, t1_oovv_ijas, t1_oovv_ijsa.conj())
    del (t1_oovv_ijas)
    del (t1_oovv_ijsa)
    del (t1_oovv_ijs)
    del (t1_oovv_ijs_b)

    # Virtual-occupied density block.
    rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)

    if self.approx_trans_moments is False or self.method == "adc(3)":
        rdm1[kshift, :nocc, nocc:] -= einsum(
            'a,A,Ia->IA',
            L1, R1, t2_ov[kshift])
        rdm1[:, :nocc, nocc:] += 2 * LR * t2_ov
        # Virtual-occupied density block.
        rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(
            0, 2, 1)

    return rdm1
