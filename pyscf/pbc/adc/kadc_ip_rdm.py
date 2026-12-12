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

"""One-particle density contractions for periodic IP-ADC roots."""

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

    n_singles = nocc
    n_doubles = nkpts * nkpts * nvir * nocc * nocc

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

    L2 = L2.reshape(nkpts, nkpts, nvir, nocc, nocc)
    R2 = R2.reshape(nkpts, nkpts, nvir, nocc, nocc)

    # Occupied-occupied density block.
    # 000
    for ki in range(nkpts):
        rdm1[ki][:nocc, :nocc] += 2 * einsum('ij,m,m->ij', kd_oc, L1, R1)
    rdm1[kshift][:nocc, :nocc] -= einsum('i,j->ij', L1, R1)
    # 101
    for ki in range(nkpts):
        for ka in range(nkpts):
            kj = kconserv[ka, ki, kshift]
            for kl in range(nkpts):
                rdm1[kl][:nocc, :nocc] += 4 * einsum(
                    'aij,aij,IJ->IJ',
                    L2[ka][ki], R2[ka][ki], kd_oc)
                rdm1[kl][:nocc, :nocc] -= 2 * einsum(
                    'aij,aji,IJ->IJ',
                    L2[ka][ki], R2[ka][kj], kd_oc)

            rdm1[kj][:nocc, :nocc] -= 2 * einsum(
                'aJi,aIi->IJ',
                L2[ka][kj], R2[ka][kj])
            rdm1[kj][:nocc, :nocc] += einsum(
                'aJi,aiI->IJ',
                L2[ka][kj], R2[ka][ki])
            rdm1[kj][:nocc, :nocc] += einsum(
                'aiJ,aIi->IJ',
                L2[ka][ki], R2[ka][kj])
            rdm1[kj][:nocc, :nocc] -= 2 * einsum(
                'aiJ,aiI->IJ',
                L2[ka][ki], R2[ka][ki])
    # 020
    for kj in range(nkpts):
        for ka in range(nkpts):
            kb = kconserv[kshift, ka, kj]
            ki = kshift
            rdm1[ki][:nocc, :nocc] += einsum(
                'J,i,Ijab,ijab->IJ',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
            rdm1[ki][:nocc, :nocc] -= 1 / 2 * einsum(
                'J,i,Ijab,ijba->IJ',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())
            rdm1[ki][:nocc, :nocc] += einsum(
                'i,I,ijab,Jjab->IJ',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
            rdm1[ki][:nocc, :nocc] -= 1 / 2 * einsum(
                'i,I,ijab,Jjba->IJ',
                L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())

            rdm1[kj][:nocc, :nocc] += 2 * einsum(
                'i,j,Iiab,Jjab->IJ',
                L1, R1, t1_oovv[kj][ki][ka], t1_oovv[kj][ki][ka].conj())
            rdm1[kj][:nocc, :nocc] -= einsum(
                'i,j,Iiab,Jjba->IJ',
                L1, R1, t1_oovv[kj][ki][ka], t1_oovv[kj][ki][kb].conj())
            for ki in range(nkpts):
                kb = kconserv[ki, ka, kj]
                rdm1[ki][:nocc, :nocc] -= 4 * einsum(
                    'i,i,Ijab,Jjab->IJ',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj()
                )
                rdm1[ki][:nocc, :nocc] += 2 * einsum(
                    'i,i,Ijab,Jjba->IJ',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj()
                )
    # Virtual-virtual density block.
    # 101
    for ki in range(nkpts):
        for ka in range(nkpts):
            kj = kconserv[ka, ki, kshift]
            rdm1[ka][nocc:, nocc:] += 2 * einsum(
                'Aij,Bij->AB',
                L2[ka][ki], R2[ka][ki])
            rdm1[ka][nocc:, nocc:] -= einsum(
                'Aij,Bji->AB',
                L2[ka][ki], R2[ka][kj])

    # 020
    for kk in range(nkpts):
        for ka in range(nkpts):
            kb = kconserv[kshift, ka, kk]
            ki = kshift
            rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                'i,j,ikBa,jkAa->AB',
                L1, R1, t1_oovv[ki][kk][ka], t1_oovv[ki][kk][ka].conj())
            rdm1[ka][nocc:, nocc:] += einsum(
                'i,j,ikBa,jkaA->AB',
                L1, R1, t1_oovv[ki][kk][ka], t1_oovv[ki][kk][kb].conj())
            rdm1[ka][nocc:, nocc:] += einsum(
                'i,j,ikaB,jkAa->AB',
                L1, R1, t1_oovv[ki][kk][kb], t1_oovv[ki][kk][ka].conj())
            rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                'i,j,ikaB,jkaA->AB',
                L1, R1, t1_oovv[ki][kk][kb], t1_oovv[ki][kk][kb].conj())

            for kj in range(nkpts):
                kb = kconserv[kj, ka, kk]
                rdm1[ka][nocc:, nocc:] += 4 * einsum(
                    'i,i,jkBa,jkAa->AB',
                    L1, R1, t1_oovv[kj][kk][ka], t1_oovv[kj][kk][ka].conj()
                )
                rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                    'i,i,jkBa,jkaA->AB',
                    L1, R1, t1_oovv[kj][kk][ka], t1_oovv[kj][kk][kb].conj()
                )

    # Occupied-virtual density block.
    for ki in range(nkpts):
        for kj in range(nkpts):
            kb = kshift
            ka = kconserv[ki, kb, kj]
            rdm1[kb][:nocc, nocc:] += einsum(
                'aij,I,ijAa->IA',
                L2[ka][ki], R1, t1_oovv[ki][kj][kb])
            rdm1[kb][:nocc, nocc:] -= 2 * einsum(
                'aij,I,ijaA->IA',
                L2[ka][ki], R1, t1_oovv[ki][kj][ka])
    for ka in range(nkpts):
        ki = kshift
        kj = kconserv[ka, ki, kshift]
        for kl in range(nkpts):
            km = kl
            rdm1[kl][:nocc, nocc:] -= 2 * einsum(
                'aij,i,IjAa->IA',
                L2[ka][ki], R1, t1_oovv[kl][kj][km])
            rdm1[kl][:nocc, nocc:] += 1 * einsum(
                'aij,i,IjaA->IA',
                L2[ka][ki], R1, t1_oovv[kl][kj][ka])
            rdm1[kl][:nocc, nocc:] += 4 * einsum(
                'aij,j,IiAa->IA',
                L2[ka][kj], R1, t1_oovv[kl][kj][km])
            rdm1[kl][:nocc, nocc:] -= 2 * einsum(
                'aij,j,IiaA->IA',
                L2[ka][kj], R1, t1_oovv[kl][kj][ka])
    for ka in range(nkpts):
        ki = kshift
        rdm1[ka][:nocc, nocc:] += 2 * einsum('i,AIi->IA', L1, R2[ka][ka])
        rdm1[ka][:nocc, nocc:] -= einsum('i,AiI->IA', L1, R2[ka][ki])

    # Virtual-occupied density block.
    for ki in range(nkpts):
        rdm1[ki][nocc:, :nocc] = rdm1[ki][:nocc, nocc:].conj().T

    if self.approx_trans_moments is False or self.method == "adc(3)":
        ki = kshift
        # Occupied-virtual density block.
        rdm1[ki][:nocc, nocc:] -= einsum('i,I,iA->IA', L1, R1, t2_ov[ki])
        for ki in range(nkpts):
            rdm1[ki][:nocc, nocc:] += 2 * einsum(
                'i,i,IA->IA',
                L1, R1, t2_ov[ki])
            # Virtual-occupied density block.
            rdm1[ki][nocc:, :nocc] = rdm1[ki][:nocc, nocc:].conj().T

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
        >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcip = kadc_rhf.KRADCIP(kmf).run(0)
        >>> excitation_results = mykradcip.kernel(1, kptlist=[0])
        >>> ket = mykradcip.renormalize_eigenvectors(
        ...     0, mykradcip.U[0].T.copy(), 1)
        >>> density = mykradcip.make_rdm1_eigenvectors(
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

    # Gather momentum partners of the ground-state doubles for exchange.
    t1_oovv_sjb = np.zeros_like(t1_oovv[0])
    t1_oovv_isb = np.zeros_like(t1_oovv[0])
    t1_oovv_sja = t1_oovv[kshift]
    t1_oovv_isa = t1_oovv[:, kshift, :, :, :, :]
    t1_oovv_ijs = t1_oovv[:, :, kshift, :, :, :]

    kj, ka = np.indices((nkpts, nkpts))
    kb = self.khelper.kconserv[kshift, ka, kj]
    t1_oovv_sjb[kj, ka] = t1_oovv_sja[kj, kb]
    t1_oovv_isb[kj, ka] = t1_oovv_isa[kj, kb]

    n_singles = nocc
    n_doubles = nkpts * nkpts * nvir * nocc * nocc
    occ_list = range(nocc)
    s1 = 0
    f1 = n_singles
    s2 = f1
    f2 = s2 + n_doubles

    rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)

    L1 = L[s1:f1]
    L2 = L[s2:f2]
    R1 = R[s1:f1]
    R2 = R[s2:f2]

    L2 = L2.reshape(nkpts, nkpts, nvir, nocc, nocc)
    R2 = R2.reshape(nkpts, nkpts, nvir, nocc, nocc)
    R2_aji = np.zeros_like(R2)
    L2_aji = np.zeros_like(L2)
    L2_jia = np.zeros_like(L2)

    # Align the exchanged holes of the left and right IP vectors.
    ka, ki = np.indices((nkpts, nkpts))
    kj = kconserv_s[ki, ka]
    R2_aji[ka, ki] = R2[ka, kj]
    L2_aji[ka, ki] = L2[ka, kj]
    L2_asj = L2[:, kshift, :, :, :]

    kconserv_s = kconserv[:, kshift, :]
    kj, ki = np.indices((nkpts, nkpts))
    ka = kconserv_s[ki, kj]
    L2_jia[kj, ki] = L2[ka, ki]

    # Occupied-occupied density block.
    # 000
    rdm1[:, occ_list, occ_list] += 2 * einsum('m,m->', L1, R1)
    rdm1[kshift, :nocc, :nocc] -= einsum('i,j->ij', L1, R1)
    # 101
    rdm1[:, occ_list, occ_list] += 4 * einsum('kKaij,kKaij->', L2, R2)
    rdm1[:, occ_list, occ_list] -= 2 * einsum('kKaij,kKaji->', L2, R2_aji)
    rdm1[:, :nocc, :nocc] -= 2 * einsum('kKaJi,kKaIi->KIJ', L2, R2)
    rdm1[:, :nocc, :nocc] += einsum('kKaJi,kKaiI->KIJ', L2, R2_aji)
    rdm1[:, :nocc, :nocc] += einsum('kKaiJ,kKaIi->KIJ', L2_aji, R2)
    rdm1[:, :nocc, :nocc] -= 2 * einsum('kKaiJ,kKaiI->KIJ', L2_aji, R2_aji)
    # 020
    rdm1[kshift, :nocc, :nocc] += einsum(
        'J,i,kKIjab,kKijab->IJ',
        L1, R1, t1_oovv_sja, t1_oovv_sja.conj())
    rdm1[kshift, :nocc, :nocc] -= 1 / 2 * einsum(
        'J,i,kKIjab,kKijba->IJ',
        L1, R1, t1_oovv_sja, t1_oovv_sjb.conj())
    rdm1[kshift, :nocc, :nocc] += einsum(
        'i,I,kKijab,kKJjab->IJ',
        L1, R1, t1_oovv_sja, t1_oovv_sja.conj())
    rdm1[kshift, :nocc, :nocc] -= 1 / 2 * einsum(
        'i,I,kKijab,kKJjba->IJ',
        L1, R1, t1_oovv_sja, t1_oovv_sjb.conj())
    rdm1[:, :nocc, :nocc] += 2 * einsum(
        'i,j,KkIiab,KkJjab->KIJ',
        L1, R1, t1_oovv_isa, t1_oovv_isa.conj())
    rdm1[:, :nocc, :nocc] -= einsum(
        'i,j,KkIiab,KkJjba->KIJ',
        L1, R1, t1_oovv_isa, t1_oovv_isb.conj())

    # Virtual-virtual density block.
    # 101
    rdm1[:, nocc:, nocc:] += 2 * einsum('KkAij,KkBij->KAB', L2, R2)
    rdm1[:, nocc:, nocc:] -= einsum('KkAij,KkBji->KAB', L2, R2_aji)
    # 020
    rdm1[:, nocc:, nocc:] -= 2 * einsum(
        'i,m,kKijBa,kKmjAa->KAB',
        L1, R1, t1_oovv_sja, t1_oovv_sja.conj())
    rdm1[:, nocc:, nocc:] += einsum(
        'i,m,kKijBa,kKmjaA->KAB',
        L1, R1, t1_oovv_sja, t1_oovv_sjb.conj())
    rdm1[:, nocc:, nocc:] += einsum(
        'i,m,kKijaB,kKmjAa->KAB',
        L1, R1, t1_oovv_sjb, t1_oovv_sja.conj())
    rdm1[:, nocc:, nocc:] -= 2 * einsum(
        'i,m,kKijaB,kKmjaA->KAB',
        L1, R1, t1_oovv_sjb, t1_oovv_sjb.conj())

    # Occupied-virtual density block.
    rdm1[kshift, :nocc, nocc:] += einsum(
        'kKaij,I,KkijAa->IA',
        L2_jia, R1, t1_oovv_ijs)
    rdm1[:, :nocc, nocc:] += 2 * einsum('i,KKAIi->KIA', L1, R2)
    rdm1[:, :nocc, nocc:] -= einsum(
        'i,KAiI->KIA',
        L1, R2[:, kshift, :, :, :])

    del (t1_oovv_sjb)
    del (t1_oovv_sja)
    del (t1_oovv_isa)
    del (t1_oovv_ijs)
    del (t1_oovv_isb)
    del (R2_aji)
    del (L2_aji)

    kj, ka = np.indices((nkpts, nkpts))
    idx0 = np.arange(nkpts)[:, None]
    # The state-specific density adds the reference occupation and weight.
    LR = np.dot(L1, R1)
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
            'KkIjab,KkJjab->IJ',
            t1_oovv_np, t1_oovv_np.conj())
        oo[ki] += 2 * einsum(
            'KkIjab,KkJjba->IJ',
            t1_oovv_np, t1_oovv_ijb.conj())
        # Virtual-virtual density block.
        vv += 4 * einsum(
            'kKijBa,kKijAa->KAB',
            t1_oovv_np, t1_oovv_np.conj())
        vv -= 2 * einsum(
            'kKijBa,kKijaA->KAB',
            t1_oovv_np, t1_oovv_ijb.conj())
        # Occupied-virtual density block.
        ov[ki] -= 2 * einsum(
            'kaij,i,kIjAa->IA',
            L2_asj, R1, t1_oovv_np[:, ki])
        ov[ki] += 1 * einsum('kaij,i,kkIjaA->IA', L2_asj, R1, t1_oovv_np)
        ov[ki] += 4 * einsum(
            'kkaij,j,kIiAa->IA',
            L2, R1, t1_oovv_np[:, ki])
        ov[ki] -= 2 * einsum('kkaij,j,kkIiaA->IA', L2, R1, t1_oovv_np)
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
    del (L2_asj)
    # Occupied-virtual density block.
    rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
        'kKaij,I,KkijaA->IA',
        L2_jia, R1, t1_oovv_ijs_b)
    del (L2_jia)
    del (t1_oovv_ijs_b)

    # Virtual-occupied density block.
    rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)

    if self.approx_trans_moments is False or self.method == "adc(3)":
        rdm1[kshift, :nocc, nocc:] -= einsum(
            'i,I,iA->IA',
            L1, R1, t2_ov[kshift])
        rdm1[:, :nocc, nocc:] += 2 * LR * t2_ov
        rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(
            0, 2, 1)

    return rdm1
