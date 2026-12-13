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

from pyscf.pbc.adc.kadc_tensor import einsum


# Contraction of the two singles vectors with the reference t1_2 block.
SINGLES_EQUATION = 'i,I,iA->IA'


def add_vector_terms(adc, rdm1, kshift, L1, L2, R1, R2):
    """Add IP vector products and return L2 ordered by both hole momenta."""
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
    return L2_jia


def add_mixed_block(ov, ki, kshift, L2, R1, direct):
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


def add_exchange_terms(adc, rdm1, kshift, L1, R1, L2_jia, t2_exchanged):
    """Contract exchanged doubles with the left two-hole vector."""
    nocc = adc.nocc
    rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
        'kKaij,I,KkijaA->IA',
        L2_jia, R1, t2_exchanged)
