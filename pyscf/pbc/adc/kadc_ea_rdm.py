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

from pyscf.pbc.adc.kadc_tensor import einsum


# Contraction of the two singles vectors with the reference t1_2 block.
SINGLES_EQUATION = 'a,A,Ia->IA'


def add_vector_terms(adc, rdm1, kshift, L1, L2, R1, R2):
    """Add EA vector products and return t2 with ka fixed to kshift."""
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
    return t2_1_ijs


def add_mixed_block(ov, ki, kshift, L2, R1, direct):
    """Accumulate EA occupied-virtual terms for one hole momentum."""
    L2_isb = L2[:, kshift]
    ov[ki] += 4 * einsum(
        'kiab,a,kIiAb->IA',
        L2_isb, R1, direct[:, ki])
    ov[ki] -= 2 * einsum('kiab,a,kkIibA->IA', L2_isb, R1, direct)
    ov[ki] -= 2 * einsum(
        'kiab,b,kIiAa->IA',
        L2_isb, R1, direct[:, ki])


def add_exchange_terms(adc, rdm1, kshift, L1, R1, t2_1_ijs, t2_exchanged):
    """Trace exchanged particle pairs into both diagonal blocks."""
    nkpts, nocc = adc.nkpts, adc.nocc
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
