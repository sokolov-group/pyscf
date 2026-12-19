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
# Authors: Samragni Banerjee <samragnibanerjee4@gmail.com>
#          Terrence Stahl <terrencestahl@gmail.com>
#         Ning-Yuan Chen <cny003@outlook.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

"""Restricted reference and IP, EA and EE ADC contraction terms.

Charged terms follow Banerjee and Sokolov (2019), DOI 10.1063/1.5131771,
with periodic momentum conservation as in DOI 10.1021/acs.jctc.2c00565.
Neutral tables adapt the spin-free equations in pyscf.adc.radc_ee.
Each table entry is (coefficient, orbital einsum, tensor names).
MomentumContractions supplies the k sums and Bloch conjugations.
"""

from functools import lru_cache, partial
from itertools import product

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_momentum import (
    MomentumContractions, iter_kpoint_batches,
)
from pyscf.pbc.adc.kadc_rhf_lib import einsum
from pyscf.pbc.lib import kpts_helper


# IP singles matrix


def add_ip_singles_second_order(self, eris, M_ij, points):
    """Accumulate the second-order IP singles correction."""
    # Matrix rows have the phase of an outgoing configuration. Conjugate
    # contractions written in the opposite (incoming) orbital order.
    nkpts = self.nkpts
    kconserv = self.khelper.kconserv
    eris_ovov = eris.ovov
    t2_1 = self.t2[0]
    # Accumulate the doubles contribution at fixed external hole momentum.
    for ki in points:
        kj = ki
        for kl in range(nkpts):
            for kd in range(nkpts):
                ke = kconserv[kj, kd, kl]
                # Reuse one local block instead of retaining four slices.
                t2_block = t2_1[ki, kl, kd]

                M_ij[ki] += 0.5 * 0.5 * einsum(
                    'ilde,jdle->ij',
                    t2_block, eris_ovov[kj, kd, kl]).conj()
                M_ij[ki] -= 0.5 * 0.5 * einsum(
                    'ilde,jeld->ij',
                    t2_block, eris_ovov[kj, ke, kl]).conj()
                M_ij[ki] += 0.5 * einsum(
                    'ilde,jdle->ij',
                    t2_block, eris_ovov[kj, kd, kl]).conj()

                t2_block = t2_1[kl, ki, kd]
                M_ij[ki] -= 0.5 * 0.5 * einsum(
                    'lide,jdle->ij',
                    t2_block, eris_ovov[kj, kd, kl]).conj()
                M_ij[ki] += 0.5 * 0.5 * einsum(
                    'lide,jeld->ij',
                    t2_block, eris_ovov[kj, ke, kl]).conj()

                t2_block = t2_1[kj, kl, kd]
                M_ij[ki] += 0.5 * 0.5 * einsum(
                    'jlde,idle->ij',
                    t2_block.conj(), eris_ovov[ki, kd, kl].conj()).conj()
                M_ij[ki] -= 0.5 * 0.5 * einsum(
                    'jlde,ield->ij',
                    t2_block.conj(), eris_ovov[ki, ke, kl].conj()).conj()
                M_ij[ki] += 0.5 * einsum(
                    'jlde,idle->ij',
                    t2_block.conj(), eris_ovov[ki, kd, kl].conj()).conj()

                t2_block = t2_1[kl, kj, kd]
                M_ij[ki] -= 0.5 * 0.5 * einsum(
                    'ljde,idle->ij',
                    t2_block.conj(), eris_ovov[ki, kd, kl].conj()).conj()
                M_ij[ki] += 0.5 * 0.5 * einsum(
                    'ljde,ield->ij',
                    t2_block.conj(), eris_ovov[ki, ke, kl].conj()).conj()


def add_ip_singles_third_order(self, eris, M_ij, points):
    """Accumulate the third-order IP singles correction."""
    for ki in points:
        _ip_singles_from_second_order_amplitudes(self, M_ij[ki], eris, ki)
        _ip_add_mixed_pairs(self, M_ij[ki], eris, ki)
        _ip_add_density_terms(self, M_ij[ki], eris, ki)
        _ip_add_hole_ladder(self, M_ij[ki], eris, ki)


def _ip_singles_from_second_order_amplitudes(adc, M_ij, eris, ki):
    """Dress the hole block with second-order singles and doubles."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t1_2 = adc.t1[0]
    t2_2 = adc.t2[1]
    for kl in range(nkpts):
        kd = kconserv[kj, ki, kl]
        M_ij += 2. * einsum(
            'ld,ldji->ij',
            t1_2[kl], eris.ovoo[kl, kd, kj]).conj()
        M_ij -= einsum(
            'ld,jdli->ij',
            t1_2[kl], eris.ovoo[kj, kd, kl]).conj()

        kd = kconserv[ki, kj, kl]
        M_ij += 2. * einsum(
            'ld,ldij->ij',
            t1_2[kl].conj(), eris.ovoo[kl, kd, ki].conj()).conj()
        M_ij -= einsum(
            'ld,idlj->ij',
            t1_2[kl].conj(), eris.ovoo[ki, kd, kl].conj()).conj()

        for kd in range(nkpts):

            ke = kconserv[kj, kd, kl]
            t2_2_ild = t2_2[ki, kl, kd]
            M_ij += 0.5 * 0.5 * einsum(
                'ilde,jdle->ij',
                t2_2_ild, eris.ovov[kj, kd, kl]).conj()
            M_ij -= 0.5 * 0.5 * einsum(
                'ilde,jeld->ij',
                t2_2_ild, eris.ovov[kj, ke, kl]).conj()
            M_ij += 0.5 * einsum(
                'ilde,jdle->ij',
                t2_2_ild, eris.ovov[kj, kd, kl]).conj()
            del t2_2_ild

            t2_2_lid = t2_2[kl, ki, kd]
            M_ij -= 0.5 * 0.5 * einsum(
                'lide,jdle->ij',
                t2_2_lid, eris.ovov[kj, kd, kl]).conj()
            M_ij += 0.5 * 0.5 * einsum(
                'lide,jeld->ij',
                t2_2_lid, eris.ovov[kj, ke, kl]).conj()

            t2_2_jld = t2_2[kj, kl, kd]
            M_ij += 0.5 * 0.5 * einsum(
                'jlde,leid->ij',
                t2_2_jld.conj(), eris.ovov[kl, ke, ki].conj()).conj()
            M_ij -= 0.5 * 0.5 * einsum(
                'jlde,ield->ij',
                t2_2_jld.conj(), eris.ovov[ki, ke, kl].conj()).conj()
            M_ij += 0.5 * einsum(
                'jlde,leid->ij',
                t2_2_jld.conj(), eris.ovov[kl, ke, ki].conj()).conj()

            t2_2_ljd = t2_2[kl, kj, kd]
            M_ij -= 0.5 * 0.5 * einsum(
                'ljde,leid->ij',
                t2_2_ljd.conj(), eris.ovov[kl, ke, ki].conj()).conj()
            M_ij += 0.5 * 0.5 * einsum(
                'ljde,ield->ij',
                t2_2_ljd.conj(), eris.ovov[ki, ke, kl].conj()).conj()


def _ip_add_mixed_pairs(adc, M_ij, eris, ki):
    """Contract mixed hole-particle pairs with ovvo and oovv."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t2_1 = adc.t2[0]
    for km, ke, kd in kpts_helper.loop_kkk(nkpts):

        kl = kconserv[kd, km, ke]
        kf = kconserv[kj, kd, kl]
        pair_mejf = einsum(
            'lmde,jldf->mejf',
            t2_1[kl, km, kd].conj(), t2_1[kj, kl, kd])
        M_ij -= 0.5 * 2 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij -= 0.5 * 2 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij += 0.5 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        M_ij += 0.5 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())

        pair_mejf = einsum(
            'mlde,ljdf->mejf',
            t2_1[km, kl, kd].conj(), t2_1[kl, kj, kd])
        M_ij -= 0.5 * 2 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij += 0.5 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        M_ij -= 0.5 * 2 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij += 0.5 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())
        del pair_mejf

        pair_mejf = einsum(
            'lmde,ljdf->mejf',
            t2_1[kl, km, kd].conj(), t2_1[kl, kj, kd])
        M_ij += 0.5 * 4 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij += 0.5 * 4 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        del pair_mejf

        pair_mejf = einsum(
            'mlde,jldf->mejf',
            t2_1[km, kl, kd].conj(), t2_1[kj, kl, kd])
        M_ij += 0.5 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij += 0.5 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        del pair_mejf


def _ip_add_density_terms(adc, M_ij, eris, ki):
    """Trace doubles pairs into occupied and virtual densities."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t2_1 = adc.t2[0]
    for km, ke, kd in kpts_helper.loop_kkk(nkpts):

        kl = kconserv[kd, km, ke]
        kf = kconserv[kl, kd, km]
        density_fe = einsum(
            'lmdf,lmde->fe',
            t2_1[kl, km, kd], t2_1[kl, km, kd].conj())
        M_ij += 3.0 * einsum(
            'fe,jief->ij',
            density_fe, eris.oovv[kj, ki, ke]).conj()
        M_ij -= 1.5 * einsum(
            'fe,jfei->ij',
            density_fe, eris.ovvo[kj, kf, ke]).conj()
        M_ij += einsum(
            'ef,jief->ij',
            density_fe.T, eris.oovv[kj, ki, ke]).conj()
        M_ij -= 0.5 * einsum(
            'ef,jfei->ij',
            density_fe.T, eris.ovvo[kj, kf, ke]).conj()
        del density_fe

        density_fe = einsum(
            'lmdf,mlde->fe',
            t2_1[kl, km, kd], t2_1[km, kl, kd].conj())
        M_ij -= 1.0 * einsum(
            'fe,jief->ij',
            density_fe, eris.oovv[kj, ki, ke]).conj()
        M_ij -= 1.0 * einsum(
            'ef,jief->ij',
            density_fe.T, eris.oovv[kj, ki, ke]).conj()
        M_ij += 0.5 * einsum(
            'fe,jfei->ij',
            density_fe, eris.ovvo[kj, kf, ke]).conj()
        M_ij += 0.5 * einsum(
            'ef,jfei->ij',
            density_fe.T, eris.ovvo[kj, kf, ke]).conj()
        del density_fe

        kl = kconserv[kd, km, ke]
        kn = kconserv[kd, kl, ke]
        density_nm = einsum(
            'lnde,lmde->nm',
            t2_1[kl, kn, kd], t2_1[kl, km, kd].conj())
        M_ij -= 3.0 * einsum(
            'nm,jinm->ij',
            density_nm, eris.oooo[kj, ki, kn]).conj()
        M_ij -= 1.0 * einsum(
            'mn,jinm->ij',
            density_nm.T, eris.oooo[kj, ki, kn]).conj()
        M_ij += 1.5 * einsum(
            'nm,jmni->ij',
            density_nm, eris.oooo[kj, km, kn]).conj()
        M_ij += 0.5 * einsum(
            'mn,jmni->ij',
            density_nm.T, eris.oooo[kj, km, kn]).conj()
        del density_nm

        density_nm = einsum(
            'lnde,mlde->nm',
            t2_1[kl, kn, kd], t2_1[km, kl, kd].conj())
        M_ij += 1.0 * einsum(
            'nm,jinm->ij',
            density_nm, eris.oooo[kj, ki, kn]).conj()
        M_ij -= 0.5 * einsum(
            'nm,jmni->ij',
            density_nm, eris.oooo[kj, km, kn]).conj()
        M_ij -= 0.5 * einsum(
            'mn,jmni->ij',
            density_nm.T, eris.oooo[kj, km, kn]).conj()
        M_ij += 1.0 * einsum(
            'mn,jinm->ij',
            density_nm.T, eris.oooo[kj, ki, kn]).conj()
        del density_nm


def _ip_add_hole_ladder(adc, M_ij, eris, ki):
    """Close the four-hole intermediates with oooo integrals."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t2_1 = adc.t2[0]
    for km, ke, kd in kpts_helper.loop_kkk(nkpts):
        kl = kconserv[kd, km, ke]
        kn = kconserv[kd, ki, ke]
        pair_inlm = einsum(
            'inde,lmde->inlm',
            t2_1[ki, kn, kd].conj(), t2_1[kl, km, kd])
        M_ij += 0.5 * 1.25 * einsum(
            'inlm,jlnm->ij',
            pair_inlm, eris.oooo[kj, kl, kn].conj())
        M_ij -= 0.5 * 0.25 * einsum(
            'inlm,jmnl->ij',
            pair_inlm, eris.oooo[kj, km, kn].conj())

        M_ij += 0.5 * 1.25 * einsum(
            'jnlm,ilnm->ij',
            pair_inlm.conj(), eris.oooo[ki, kl, kn])
        M_ij -= 0.5 * 0.25 * einsum(
            'jnlm,imnl->ij',
            pair_inlm.conj(), eris.oooo[ki, km, kn])
        del pair_inlm

        pair_inlm = einsum(
            'nide,mlde->inlm',
            t2_1[kn, ki, kd].conj(), t2_1[km, kl, kd])
        M_ij += 0.5 * 0.25 * einsum(
            'inlm,jlnm->ij',
            pair_inlm, eris.oooo[kj, kl, kn].conj())
        M_ij -= 0.5 * 0.25 * einsum(
            'inlm,jmnl->ij',
            pair_inlm, eris.oooo[kj, km, kn].conj())
        M_ij += 0.5 * 0.25 * einsum(
            'jnlm,ilnm->ij',
            pair_inlm.conj(), eris.oooo[ki, kl, kn])
        M_ij -= 0.5 * 0.25 * einsum(
            'jnlm,imnl->ij',
            pair_inlm.conj(), eris.oooo[ki, km, kn])

        pair_inml = einsum(
            'inde,mlde->inml',
            t2_1[ki, kn, kd].conj(), t2_1[km, kl, kd])
        M_ij -= 0.5 * 0.5 * einsum(
            'inml,jlnm->ij',
            pair_inml, eris.oooo[kj, kl, kn].conj())
        M_ij += 0.5 * 0.25 * einsum(
            'inml,jmnl->ij',
            pair_inml, eris.oooo[kj, km, kn].conj())

        M_ij -= 0.5 * 0.5 * einsum(
            'jnml,ilnm->ij',
            pair_inml.conj(), eris.oooo[ki, kl, kn])
        M_ij += 0.5 * 0.25 * einsum(
            'jnml,imnl->ij',
            pair_inml.conj(), eris.oooo[ki, km, kn])
        del pair_inml

        pair_inml = einsum(
            'nide,lmde->inml',
            t2_1[kn, ki, kd].conj(), t2_1[kl, km, kd])
        M_ij += 0.5 * 0.25 * einsum(
            'inml,jmnl->ij',
            pair_inml, eris.oooo[kj, km, kn].conj())
        M_ij += 0.5 * 0.25 * einsum(
            'jnml,imnl->ij',
            pair_inml.conj(), eris.oooo[ki, km, kn])
        del pair_inml


# IP matrix action


def apply_ip_adc2_terms(context, kj, kk, r1, r2, sigma1, sigma2):
    """Accumulate the lowest-order IP singles–doubles coupling."""
    contract = context.einsum
    ka = context.kconserv[kk, context.kshift, kj]
    direct = context.gather('ovoo', (kj, ka, kk))
    exchange = context.gather('ovoo', (kk, ka, kj)).swapaxes(1, 3)
    sigma1 += contract(
        'tjaki,tajk->i', (2 * direct - exchange).conj(), r2[ka, kj])
    e_occ, e_vir = context.data['eo'], context.data['ev']
    energy_gap = (e_occ[kj, None, :, None] + e_occ[kk, None, None, :]
                  - e_vir[ka, :, None, None])
    sigma2[ka, kj] = energy_gap * r2[ka, kj] + contract(
        'tjaki,i->tajk', direct, r1)


def apply_ip_doubles_interaction(context, kj, kk, kh, r2, sigma2):
    """Apply the first-order doubles interaction."""
    contract, conserve = context.einsum, context.kconserv
    ka = conserve[kk, context.kshift, kj]
    ki = conserve[kj, kh, kk]
    block = -0.5 * contract(
        'tkijh,tahi->tajk',
        context.gather('oooo', (kk, ki, kj)), r2[ka, kh])
    block -= 0.5 * contract(
        'tkhji,taih->tajk',
        context.gather('oooo', (kk, kh, kj)), r2[ka, ki])
    # The two equivalent internal-hole sums have identical dummy indices.
    kb = conserve[ka, kk, kh]
    block += contract(
        'tkhba,tbjh->tajk',
        context.gather('oovv', (kk, kh, kb)), r2[kb, kj])
    kb = conserve[ka, kj, kh]
    block += contract(
        'tjhba,tbhk->tajk',
        context.gather('oovv', (kj, kh, kb)), r2[kb, kh])
    ovvo = context.gather('ovvo', (kj, ka, kb))
    block += contract('tjabh,tbkh->tajk', ovvo, r2[kb, kk])
    block -= 2 * contract('tjabh,tbhk->tajk', ovvo, r2[kb, kh])
    np.add.at(sigma2, (ka, kj), block)


def apply_ip_third_order_coupling(context, kj, kk, kb,
                                  r1, r2, sigma1, sigma2):
    """Apply the ADC(3) corrections to the singles–doubles coupling."""
    contract, conserve = context.einsum, context.kconserv
    ka = conserve[kj, context.kshift, kk]
    kd = conserve[kj, kb, kk]
    ki = conserve[kd, ka, kb]
    direct = context.gather('t2_1', (kj, kk, kb))
    exchange = context.gather('t2_1', (kk, kj, kb)).swapaxes(1, 2)
    r2_diff = r2[ka, kj] - r2[ka, kk].swapaxes(2, 3)
    pair = contract('tjkbd,tajk->tabd', direct, r2[ka, kj])
    antisym = 0.25 * contract(
        'tjkbd,tajk->tabd', direct - exchange, r2_diff)
    ovvv = context.gather('ovvv', (ki, kd, ka))
    sigma1 += contract('tabd,tidab->i', pair + antisym, ovvv)
    sigma1 -= contract(
        'tabd,tibad->i', antisym, context.gather('ovvv', (ki, kb, ka)))
    virtual = contract('i,tidab->tdba', r1, ovvv.conj())
    block = contract('tdba,tjkbd->tajk', virtual, direct.conj())

    # The two occupied contractions coincide after interchanging j and k.
    kh = conserve[ka, kj, kb]
    ki = conserve[kk, kh, kb]
    t2_block = context.gather('t2_1', (kj, kh, ka))
    exchange = context.gather('t2_1', (kh, kj, ka)).swapaxes(1, 2)
    t2_diff = t2_block - exchange
    mixed = contract(
        'thjba,tajk->tbhk',
        context.gather('t2_1', (kh, kj, kb)), r2[ka, kj])
    mixed += contract('tjhab,tajk->tbhk', t2_diff, r2_diff)
    forward = contract('tjhab,tajk->tbhk', t2_diff, r2[ka, kj])
    forward += contract('tjhab,tajk->tbhk', t2_block, r2_diff)
    reverse = contract(
        'tjhba,takj->tbhk',
        context.gather('t2_1', (kj, kh, kb)), r2[ka, kk])
    sigma1 += contract(
        'tbhk,thbik->i', mixed + forward,
        context.gather('ovoo', (kh, kb, ki)))
    sigma1 -= contract(
        'tbhk,tibhk->i', mixed + reverse,
        context.gather('ovoo', (ki, kb, kh)))

    # Reverse coupling. Here the third free momentum is an occupied line.
    kh = kb
    kb = conserve[kj, ka, kh]
    ki = conserve[kk, kh, kb]
    left = contract(
        'i,thbik->tkbh', r1, context.gather('ovoo', (kh, kb, ki)).conj())
    right = contract(
        'i,tibhk->tkbh', r1, context.gather('ovoo', (ki, kb, kh)).conj())
    t2_block = context.gather('t2_1', (kh, kj, kb))
    block += contract('tkbh,thjba->tajk', left - right, t2_block.conj())
    t2_diff = (context.gather('t2_1', (kj, kh, ka))
               - context.gather('t2_1', (kh, kj, ka)).swapaxes(1, 2))
    block += contract('tkbh,tjhab->tajk', left, t2_diff.conj())
    kb = conserve[kk, ka, kh]
    ki = conserve[kj, kh, kb]
    right = contract(
        'i,tibhj->tjbh', r1, context.gather('ovoo', (ki, kb, kh)).conj())
    t2_block = context.gather('t2_1', (kk, kh, kb))
    block -= contract('tjbh,tkhba->tajk', right, t2_block.conj())
    np.add.at(sigma2, (ka, kj), block)


def apply_ip_streamed_terms(adc, eris, kshift, r1, r2,
                            sigma1, sigma2, method):
    """Add the matrix-vector terms using bounded integral blocks."""
    _ip_apply_streamed_adc2_terms(adc, eris, kshift, r1, r2, sigma1, sigma2)
    if method in ('adc(2)-x', 'adc(3)'):
        _ip_apply_streamed_doubles_interaction(adc, eris, kshift, r2, sigma2)
    if method == 'adc(3)':
        _ip_ovvv_to_singles(adc, eris, kshift, r2, sigma1)
        _ip_ovvv_to_doubles(adc, eris, kshift, r1, sigma2)
        _ip_ovoo_to_singles(adc, eris, kshift, r2, sigma1)
        _ip_ovoo_to_doubles(adc, eris, kshift, r1, sigma2)


def _ip_apply_streamed_adc2_terms(adc, eris, kshift, r1, r2,
                                  sigma1, sigma2):
    """Add ADC(2) couplings and the independent doubles energies."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    e_occ, e_vir = adc.e_occ, adc.e_vir
    # Couple the two-hole/one-particle amplitudes back to singles.
    eris_ovoo = eris.ovoo
    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kk, kshift, kj]

            sigma1 += 2. * einsum(
                'jaki,ajk->i',
                eris_ovoo[kj, ka, kk].conj(), r2[ka, kj])
            sigma1 -= einsum(
                'kaji,ajk->i',
                eris_ovoo[kk, ka, kj].conj(), r2[ka, kj])
            # Accumulate the reverse coupling in the doubles rows.
            sigma2[ka, kj] += einsum(
                'jaki,i->ajk',
                eris_ovoo[kj, ka, kk], r1)

            # Apply the independent-orbital energies to the IP doubles.
            sigma2[ka, kj] -= einsum('a,ajk->ajk', e_vir[ka], r2[ka, kj])
            sigma2[ka, kj] += einsum('j,ajk->ajk', e_occ[kj], r2[ka, kj])
            sigma2[ka, kj] += einsum('k,ajk->ajk', e_occ[kk], r2[ka, kj])


def _ip_apply_streamed_doubles_interaction(adc, eris, kshift, r2, sigma2):
    """Add the doubles interactions shared by ADC(2)-x and ADC(3)."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    eris_oooo = eris.oooo
    eris_oovv = eris.oovv
    eris_ovvo = eris.ovvo

    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kk, kshift, kj]
            for kl in range(nkpts):
                ki = kconserv[kj, kl, kk]

                sigma2[ka, kj] -= 0.5 * einsum(
                    'kijl,ali->ajk',
                    eris_oooo[kk, ki, kj], r2[ka, kl])
                sigma2[ka, kj] -= 0.5 * einsum(
                    'klji,ail->ajk',
                    eris_oooo[kk, kl, kj], r2[ka, ki])

            for kl in range(nkpts):
                kb = kconserv[ka, kk, kl]
                sigma2[ka, kj] += 0.5 * einsum(
                    'klba,bjl->ajk',
                    eris_oovv[kk, kl, kb], r2[kb, kj])

                kb = kconserv[kl, kj, ka]
                sigma2[ka, kj] += 0.5 * einsum(
                    'jabl,bkl->ajk',
                    eris_ovvo[kj, ka, kb], r2[kb, kk])
                sigma2[ka, kj] -= einsum(
                    'jabl,blk->ajk',
                    eris_ovvo[kj, ka, kb], r2[kb, kl])
                kb = kconserv[ka, kj, kl]
                sigma2[ka, kj] += 0.5 * einsum(
                    'jlba,blk->ajk',
                    eris_oovv[kj, kl, kb], r2[kb, kl])

            for ki in range(nkpts):
                kb = kconserv[ka, kk, ki]
                sigma2[ka, kj] += 0.5 * einsum(
                    'kiba,bji->ajk',
                    eris_oovv[kk, ki, kb], r2[kb, kj])

                kb = kconserv[ka, kj, ki]
                sigma2[ka, kj] += 0.5 * einsum(
                    'jiba,bik->ajk',
                    eris_oovv[kj, ki, kb], r2[kb, ki])
                sigma2[ka, kj] -= einsum(
                    'jabi,bik->ajk',
                    eris_ovvo[kj, ka, kb], r2[kb, ki])
                kb = kconserv[ki, kj, ka]
                sigma2[ka, kj] += 0.5 * einsum(
                    'jabi,bki->ajk',
                    eris_ovvo[kj, ka, kb], r2[kb, kk])


def _ip_ovvv_to_singles(adc, eris, kshift, r2, sigma1):
    """Contract the virtual pair with r2 before applying ovvv."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    t2_1 = adc.t2[0]
    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kj, kshift, kk]

            for kb in range(nkpts):
                kc = kconserv[kj, kb, kk]
                temp_1 = einsum(
                    'jkbc,ajk->abc',
                    t2_1[kj, kk, kb], r2[ka, kj])
                temp = 0.25 * einsum(
                    'jkbc,ajk->abc',
                    t2_1[kj, kk, kb], r2[ka, kj])
                temp -= 0.25 * einsum(
                    'jkbc,akj->abc',
                    t2_1[kj, kk, kb], r2[ka, kk])
                temp -= 0.25 * einsum(
                    'kjbc,ajk->abc',
                    t2_1[kk, kj, kb], r2[ka, kj])
                temp += 0.25 * einsum(
                    'kjbc,akj->abc',
                    t2_1[kk, kj, kb], r2[ka, kk])
                ki = kconserv[kc, ka, kb]
                if eris.ovvv is None:
                    chunk_size = min(adc.chunk_size, nocc)
                    a = 0
                    for p in range(0, nocc, chunk_size):
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[ki, kc],
                            eris.Lvv[ka, kb],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        k = eris_ovvv.shape[0]
                        sigma1[a:a + k] += einsum(
                            'abc,icab->i',
                            temp_1, eris_ovvv)
                        sigma1[a:a + k] += einsum(
                            'abc,icab->i',
                            temp, eris_ovvv)
                        del eris_ovvv
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[ki, kb],
                            eris.Lvv[ka, kc],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        sigma1[a:a + k] -= einsum(
                            'abc,ibac->i',
                            temp, eris_ovvv)
                        del eris_ovvv
                        a += k
                else:
                    eris_ovvv = eris.ovvv
                    sigma1 += einsum(
                        'abc,icab->i',
                        temp_1, eris_ovvv[ki, kc, ka])
                    sigma1 += einsum(
                        'abc,icab->i',
                        temp, eris_ovvv[ki, kc, ka])
                    sigma1 -= einsum(
                        'abc,ibac->i',
                        temp, eris_ovvv[ki, kb, ka])
                    del eris_ovvv


def _ip_ovvv_to_doubles(adc, eris, kshift, r1, sigma2):
    """Sum r1 over occupied slices before applying the doubles amplitudes."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    t2_1 = adc.t2[0]
    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kj, kshift, kk]
            for kc in range(nkpts):
                kb = kconserv[kj, kc, kk]
                ki = kconserv[kb, ka, kc]
                if eris.ovvv is None:
                    chunk_size = min(adc.chunk_size, nocc)
                    # Contract the full occupied index across
                    # slices before applying the amplitudes.
                    temp = np.zeros((nvir,) * 3, dtype=sigma2.dtype)
                    a = 0
                    for p in range(0, nocc, chunk_size):

                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[ki, kc],
                            eris.Lvv[ka, kb],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        k = eris_ovvv.shape[0]
                        temp += einsum(
                            'i,icab->cba',
                            r1[a:a + k], eris_ovvv.conj())
                        del eris_ovvv
                        a += k
                else:
                    eris_ovvv = eris.ovvv
                    temp = einsum(
                        'i,icab->cba',
                        r1, eris_ovvv[ki, kc, ka].conj())
                    del eris_ovvv
                sigma2[ka, kj] += einsum(
                    'cba,jkbc->ajk',
                    temp, t2_1[kj, kk, kb].conj())


def _ip_ovoo_to_singles(adc, eris, kshift, r2, sigma1):
    """Dress the hole row with ovoo and first-order doubles."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    t2_1 = adc.t2[0]
    eris_ovoo = eris.ovoo
    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kj, kshift, kk]
            for kb in range(nkpts):
                kl = kconserv[ka, kj, kb]

                temp = einsum(
                    'ljba,ajk->blk',
                    t2_1[kl, kj, kb], r2[ka, kj])
                temp_2 = einsum(
                    'jlba,akj->blk',
                    t2_1[kj, kl, kb], r2[ka, kk])

                t2_1_jla = t2_1[kj, kl, ka]
                temp += einsum(
                    'jlab,ajk->blk',
                    t2_1_jla, r2[ka, kj])
                temp -= einsum(
                    'jlab,akj->blk',
                    t2_1_jla, r2[ka, kk])

                temp_1 = einsum(
                    'jlab,ajk->blk',
                    t2_1_jla, r2[ka, kj])
                temp_1 -= einsum(
                    'jlab,akj->blk',
                    t2_1_jla, r2[ka, kk])
                temp_1 += einsum(
                    'jlab,ajk->blk',
                    t2_1_jla, r2[ka, kj])
                del t2_1_jla

                t2_1_lja = t2_1[kl, kj, ka]
                temp -= einsum(
                    'ljab,ajk->blk',
                    t2_1_lja, r2[ka, kj])
                temp += einsum(
                    'ljab,akj->blk',
                    t2_1_lja, r2[ka, kk])

                temp_1 -= einsum(
                    'ljab,ajk->blk',
                    t2_1_lja, r2[ka, kj])
                del t2_1_lja

                ki = kconserv[kk, kl, kb]
                sigma1 += 0.5 * einsum(
                    'blk,lbik->i',
                    temp, eris_ovoo[kl, kb, ki])
                sigma1 -= 0.5 * einsum(
                    'blk,iblk->i',
                    temp, eris_ovoo[ki, kb, kl])
                sigma1 += 0.5 * einsum(
                    'blk,lbik->i',
                    temp_1, eris_ovoo[kl, kb, ki])
                sigma1 -= 0.5 * einsum(
                    'blk,iblk->i',
                    temp_2, eris_ovoo[ki, kb, kl])
                del temp
                del temp_1
                del temp_2

            for kb in range(nkpts):
                kl = kconserv[ka, kk, kb]

                temp = -einsum(
                    'lkba,akj->blj',
                    t2_1[kl, kk, kb], r2[ka, kk])
                temp_2 = -einsum(
                    'klba,ajk->blj',
                    t2_1[kk, kl, kb], r2[ka, kj])

                t2_1_kla = t2_1[kk, kl, ka]
                temp -= einsum(
                    'klab,akj->blj',
                    t2_1_kla, r2[ka, kk])
                temp += einsum(
                    'klab,ajk->blj',
                    t2_1_kla, r2[ka, kj])
                temp_1 = -2.0 * einsum(
                    'klab,akj->blj',
                    t2_1_kla, r2[ka, kk])
                temp_1 += einsum(
                    'klab,ajk->blj',
                    t2_1_kla, r2[ka, kj])
                del t2_1_kla

                t2_1_lka = t2_1[kl, kk, ka]
                temp += einsum(
                    'lkab,akj->blj',
                    t2_1_lka, r2[ka, kk])
                temp -= einsum(
                    'lkab,ajk->blj',
                    t2_1_lka, r2[ka, kj])
                temp_1 += einsum(
                    'lkab,akj->blj',
                    t2_1_lka, r2[ka, kk])
                del t2_1_lka

                ki = kconserv[kj, kl, kb]
                sigma1 -= 0.5 * einsum(
                    'blj,lbij->i',
                    temp, eris_ovoo[kl, kb, ki])
                sigma1 += 0.5 * einsum(
                    'blj,iblj->i',
                    temp, eris_ovoo[ki, kb, kl])
                sigma1 -= 0.5 * einsum(
                    'blj,lbij->i',
                    temp_1, eris_ovoo[kl, kb, ki])
                sigma1 += 0.5 * einsum(
                    'blj,iblj->i',
                    temp_2, eris_ovoo[ki, kb, kl])

                del temp
                del temp_1
                del temp_2


def _ip_ovoo_to_doubles(adc, eris, kshift, r1, sigma2):
    """Add the reverse ovoo coupling to the two-hole rows."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    t2_1 = adc.t2[0]
    eris_ovoo = eris.ovoo
    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kk, kshift, kj]
            for kl in range(nkpts):
                kb = kconserv[kj, ka, kl]
                ki = kconserv[kk, kl, kb]
                temp_1 = einsum(
                    'i,lbik->kbl',
                    r1, eris_ovoo[kl, kb, ki].conj())
                temp = einsum(
                    'i,lbik->kbl',
                    r1, eris_ovoo[kl, kb, ki].conj())
                temp -= einsum(
                    'i,iblk->kbl',
                    r1, eris_ovoo[ki, kb, kl].conj())

                sigma2[ka, kj] += einsum(
                    'kbl,ljba->ajk',
                    temp, t2_1[kl, kj, kb].conj())
                sigma2[ka, kj] += einsum(
                    'kbl,jlab->ajk',
                    temp_1, t2_1[kj, kl, ka].conj())
                sigma2[ka, kj] -= einsum(
                    'kbl,ljab->ajk',
                    temp_1, t2_1[kl, kj, ka].conj())

                kb = kconserv[kk, ka, kl]
                ki = kconserv[kj, kl, kb]
                temp_2 = -einsum(
                    'i,iblj->jbl',
                    r1, eris_ovoo[ki, kb, kl].conj())
                sigma2[ka, kj] += einsum(
                    'jbl,klba->ajk',
                    temp_2, t2_1[kk, kl, kb].conj())


# IP transition moments


def ip_transition_orbital(adc, orb, kshift):
    """Build one IP transition row for the active MO at kshift."""
    nkpts, nocc = adc.nkpts, adc.nocc
    t2_1 = adc.t2[0]
    # ADC(3) and full ADC(2)-x transitions include second-order doubles.
    orders = 2 if adc._needs_t2_2 else 1
    T1 = np.zeros(adc.singles_shape, dtype=np.complex128)
    T2 = np.zeros(adc.doubles_shape, dtype=np.complex128)

    # Build the leading one-hole transition amplitudes.
    if orb < nocc:
        T1[orb] = 1.0
        for kk in range(nkpts):
            for kc in range(nkpts):
                kd = adc.khelper.kconserv[kk, kc, kshift]
                ki = adc.khelper.kconserv[kc, kk, kd]
                T1 += 0.25 * einsum(
                    'kdc,ikdc->i',
                    t2_1[kk, kshift, kd][:, orb, :, :].conj(),
                    t2_1[ki, kk, kd])
                T1 -= 0.25 * einsum(
                    'kcd,ikdc->i',
                    t2_1[kk, kshift, kc][:, orb, :, :].conj(),
                    t2_1[ki, kk, kd])
                T1 -= 0.25 * einsum(
                    'kdc,ikcd->i',
                    t2_1[kk, kshift, kd][:, orb, :, :].conj(),
                    t2_1[ki, kk, kc])
                T1 += 0.25 * einsum(
                    'kcd,ikcd->i',
                    t2_1[kk, kshift, kc][:, orb, :, :].conj(),
                    t2_1[ki, kk, kc])
                T1 -= 0.25 * einsum(
                    'kdc,ikdc->i',
                    t2_1[kshift, kk, kd][orb, :, :, :].conj(),
                    t2_1[ki, kk, kd])
                T1 -= 0.25 * einsum(
                    'kcd,ikcd->i',
                    t2_1[kshift, kk, kc][orb, :, :, :].conj(),
                    t2_1[ki, kk, kc])
    else:
        if not adc.approx_trans_moments or adc.method == 'adc(3)':
            t1_2 = adc.t1[0]
            T1 += t1_2[kshift][:, (orb - nocc)]

        for ki in range(nkpts):
            for kj in range(nkpts):
                ka = adc.khelper.kconserv[kj, kshift, ki]
                for doubles in adc.t2[:orders]:
                    block = doubles[ki, kj, ka].transpose(2, 3, 1, 0)
                    T2[ka, kj] -= block[:, orb - nocc]

    if adc.method == 'adc(3)':
        _ip_add_third_order_transition(adc, T1, orb, kshift)
    # Include exchange of the two holes in the spin-adapted row.
    row = np.empty(adc.vector_size(), dtype=T2.dtype)
    row[:adc.n_singles] = T1
    output = row[adc.n_singles:].reshape(adc.doubles_shape)
    partners = adc.khelper.kconserv[kshift]
    for ka, ki in np.ndindex(T2.shape[:2]):
        kj = partners[ki, ka]
        output[ka, ki] = (
            2 * T2[ka, ki]
            - T2[ka, kj].swapaxes(1, 2))
    return row


def _ip_add_third_order_transition(adc, T1, orb, kshift):
    """Add third-order singles terms for one transition orbital."""
    nkpts, nocc = adc.nkpts, adc.nocc
    t1_2 = adc.t1[0]
    t2_1, t2_2 = adc.t2[:2]
    if orb < nocc:
        for kk in range(nkpts):
            for kc in range(nkpts):
                kd = adc.khelper.kconserv[kk, kc, kshift]
                ki = adc.khelper.kconserv[kd, kk, kc]
                T1 += 0.25 * einsum(
                    'kdc,ikdc->i',
                    t2_1[kk, ki, kd][:, orb, :, :].conj(),
                    t2_2[ki, kk, kd])
                T1 -= 0.25 * einsum(
                    'kcd,ikdc->i',
                    t2_1[kk, ki, kc][:, orb, :, :].conj(),
                    t2_2[ki, kk, kd])
                T1 -= 0.25 * einsum(
                    'kdc,ikcd->i',
                    t2_1[kk, ki, kd][:, orb, :, :].conj(),
                    t2_2[ki, kk, kc])
                T1 += 0.25 * einsum(
                    'kcd,ikcd->i',
                    t2_1[kk, ki, kc][:, orb, :, :].conj(),
                    t2_2[ki, kk, kc])
                T1 -= 0.25 * einsum(
                    'kdc,ikdc->i',
                    t2_1[ki, kk, kd][orb, :, :, :].conj(),
                    t2_2[ki, kk, kd])
                T1 -= 0.25 * einsum(
                    'kcd,ikcd->i',
                    t2_1[ki, kk, kc][orb, :, :, :].conj(),
                    t2_2[ki, kk, kc])

                T1 += 0.25 * einsum(
                    'ikdc,kdc->i',
                    t2_1[ki, kk, kd],
                    t2_2[kk, ki, kd][:, orb, :, :].conj())
                T1 -= 0.25 * einsum(
                    'ikcd,kdc->i',
                    t2_1[ki, kk, kc],
                    t2_2[kk, ki, kd][:, orb, :, :].conj())
                T1 -= 0.25 * einsum(
                    'ikdc,kcd->i',
                    t2_1[ki, kk, kd],
                    t2_2[kk, ki, kc][:, orb, :, :].conj())
                T1 += 0.25 * einsum(
                    'ikcd,kcd->i',
                    t2_1[ki, kk, kc],
                    t2_2[kk, ki, kc][:, orb, :, :].conj())
                T1 -= 0.25 * einsum(
                    'ikcd,kcd->i',
                    t2_1[ki, kk, kc],
                    t2_2[ki, kk, kc][orb, :, :, :].conj())
                T1 -= 0.25 * einsum(
                    'ikdc,kdc->i',
                    t2_1[ki, kk, kd],
                    t2_2[ki, kk, kd][orb, :, :, :].conj())
    else:
        # The contracted occupied and virtual indices of t1
        # have the same momentum. The free hole is at kshift.
        for kk in range(nkpts):
            singles = t1_2[kk].conj()
            virtual = orb - nocc
            T1 += einsum(
                'kic,kc->i',
                t2_1[kk, kshift, kk][:, :, :, virtual], singles)
            T1 -= 0.5 * einsum(
                'ikc,kc->i',
                t2_1[kshift, kk, kk][:, :, :, virtual], singles)


# EA singles matrix


def add_ea_singles_second_order(self, eris, M_ab, points):
    """Accumulate the second-order EA singles correction."""
    # Matrix rows have the phase of an outgoing configuration. Conjugate
    # contractions written in the opposite (incoming) orbital order.
    nkpts = self.nkpts
    kconserv = self.khelper.kconserv
    eris_ovov = eris.ovov
    # Accumulate the doubles contribution at fixed external particle
    # momentum.
    for ka in points:
        kb = ka
        for kl in range(nkpts):
            for km in range(nkpts):

                kd = kconserv[kl, ka, km]
                t2_1_mla = self.t2[0][km, kl, ka]
                M_ab[ka] += 0.5 * 0.5 * einsum(
                    'mlad,lbmd->ab',
                    t2_1_mla, eris_ovov[kl, kb, km]).conj()
                M_ab[ka] -= 0.5 * 0.5 * einsum(
                    'mlad,ldmb->ab',
                    t2_1_mla, eris_ovov[kl, kd, km]).conj()

                t2_1_lma = self.t2[0][kl, km, ka]
                M_ab[ka] -= 0.5 * 0.5 * einsum(
                    'lmad,lbmd->ab',
                    t2_1_lma, eris_ovov[kl, kb, km]).conj()
                M_ab[ka] -= 0.5 * einsum(
                    'lmad,lbmd->ab',
                    t2_1_lma, eris_ovov[kl, kb, km]).conj()
                M_ab[ka] += 0.5 * 0.5 * einsum(
                    'lmad,ldmb->ab',
                    t2_1_lma, eris_ovov[kl, kd, km]).conj()
                del t2_1_lma

                t2_1_lmb = self.t2[0][kl, km, kb]
                M_ab[ka] -= 0.5 * 0.5 * einsum(
                    'lmbd,lamd->ab',
                    t2_1_lmb.conj(), eris_ovov[kl, ka, km].conj()).conj()
                M_ab[ka] -= 0.5 * einsum(
                    'lmbd,lamd->ab',
                    t2_1_lmb.conj(), eris_ovov[kl, ka, km].conj()).conj()
                M_ab[ka] += 0.5 * 0.5 * einsum(
                    'lmbd,ldma->ab',
                    t2_1_lmb.conj(), eris_ovov[kl, kd, km].conj()).conj()
                del t2_1_lmb

                t2_1_mlb = self.t2[0][km, kl, kb]
                M_ab[ka] += 0.5 * 0.5 * einsum(
                    'mlbd,lamd->ab',
                    t2_1_mlb.conj(), eris_ovov[kl, ka, km].conj()).conj()
                M_ab[ka] -= 0.5 * 0.5 * einsum(
                    'mlbd,ldma->ab',
                    t2_1_mlb.conj(), eris_ovov[kl, kd, km].conj()).conj()
                del t2_1_mlb


def add_ea_singles_third_order(self, eris, M_ab, points):
    """Accumulate the third-order EA singles correction."""
    start = logger.process_clock(), logger.perf_counter()
    _ea_singles_from_t1_second_order(self, M_ab, eris, points)
    logger.timer_debug1(self, 'ADC(3) particle singles and ovvv', *start)
    for ka in points:
        _ea_singles_from_t2_second_order(self, M_ab[ka], eris, ka)
        _ea_add_mixed_pairs(self, M_ab[ka], eris, ka)
        _ea_add_occupied_density(self, M_ab[ka], eris, ka)
        _ea_add_virtual_ladder(self, M_ab[ka], eris, ka)


def _ea_singles_from_t1_second_order(adc, M_ab, eris, points):
    """Contract second-order singles with stored or sliced ovvv."""
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    kconserv = adc.khelper.kconserv
    t1_2 = adc.t1[0]
    for ka in points:
        kb = ka
        for kl in range(nkpts):

            if eris.ovvv is None:
                chunk_size = adc.chunk_size
                chunk_size = min(chunk_size, nocc)
                a = 0
                for p in range(0, nocc, chunk_size):
                    kd = kconserv[ka, kb, kl]
                    eris_ovvv = (_ChemistsERIs.ovvv_df(
                        eris.Lov[kl, kd],
                        eris.Lvv[ka, kb],
                        p,
                        chunk_size).reshape(
                        -1, nvir, nvir, nvir) / nkpts)
                    k = eris_ovvv.shape[0]
                    M_ab[ka] += 2.0 * einsum(
                        'ld,ldab->ab',
                        t1_2[kl][a:a + k], eris_ovvv).conj()
                    del eris_ovvv
                    kd = kconserv[kb, ka, kl]
                    eris_ovvv = (_ChemistsERIs.ovvv_df(
                        eris.Lov[kl, kd],
                        eris.Lvv[kb, ka],
                        p,
                        chunk_size).reshape(
                        -1, nvir, nvir, nvir) / nkpts)
                    k = eris_ovvv.shape[0]
                    M_ab[ka] += 2.0 * einsum(
                        'ld,ldba->ab',
                        t1_2[kl][a:a + k].conj(), eris_ovvv.conj()).conj()
                    del eris_ovvv
                    kd = kconserv[ka, kb, kl]
                    eris_ovvv = (_ChemistsERIs.ovvv_df(
                        eris.Lov[kl, kb],
                        eris.Lvv[ka, kd],
                        p,
                        chunk_size).reshape(
                        -1, nvir, nvir, nvir) / nkpts)
                    k = eris_ovvv.shape[0]
                    M_ab[ka] -= einsum(
                        'ld,lbad->ab',
                        t1_2[kl][a:a + k], eris_ovvv).conj()
                    del eris_ovvv
                    kd = kconserv[kb, ka, kl]
                    eris_ovvv = (_ChemistsERIs.ovvv_df(
                        eris.Lov[kl, ka],
                        eris.Lvv[kb, kd],
                        p,
                        chunk_size).reshape(
                        -1, nvir, nvir, nvir) / nkpts)
                    k = eris_ovvv.shape[0]
                    M_ab[ka] -= einsum(
                        'ld,labd->ab',
                        t1_2[kl, a:a + k].conj(), eris_ovvv.conj()).conj()
                    del eris_ovvv
                    a += k

            else:
                eris_ovvv = eris.ovvv
                kd = kconserv[ka, kb, kl]
                M_ab[ka] += 2. * einsum(
                    'ld,ldab->ab',
                    t1_2[kl], eris_ovvv[kl, kd, ka]).conj()
                M_ab[ka] -= einsum(
                    'ld,lbad->ab',
                    t1_2[kl], eris_ovvv[kl, kb, ka]).conj()
                kd = kconserv[kb, ka, kl]
                M_ab[ka] += 2.0 * einsum(
                    'ld,ldba->ab',
                    t1_2[kl].conj(), eris_ovvv[kl, kd, kb].conj()).conj()
                M_ab[ka] -= einsum(
                    'ld,labd->ab',
                    t1_2[kl].conj(), eris_ovvv[kl, ka, kb].conj()).conj()


def _ea_singles_from_t2_second_order(adc, M_ab, eris, ka):
    """Dress the particle block with second-order doubles."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kb = ka
    t2_2 = adc.t2[1]
    for kl in range(nkpts):
        for km in range(nkpts):
            kd = kconserv[km, ka, kl]

            t2_2_lma = t2_2[kl, km, ka]
            M_ab -= 0.5 * 0.5 * einsum(
                'lmad,lbmd->ab',
                t2_2_lma, eris.ovov[kl, kb, km]).conj()
            M_ab += 0.5 * 0.5 * einsum(
                'lmad,ldmb->ab',
                t2_2_lma, eris.ovov[kl, kd, km]).conj()
            M_ab -= 0.5 * einsum(
                'lmad,lbmd->ab',
                t2_2_lma, eris.ovov[kl, kb, km]).conj()

            t2_2_mla = t2_2[km, kl, ka]
            M_ab += 0.5 * 0.5 * einsum(
                'mlad,lbmd->ab',
                t2_2_mla, eris.ovov[kl, kb, km]).conj()
            M_ab -= 0.5 * 0.5 * einsum(
                'mlad,ldmb->ab',
                t2_2_mla, eris.ovov[kl, kd, km]).conj()

            t2_2_lmb = t2_2[kl, km, kb]
            M_ab -= 0.5 * 0.5 * einsum(
                'lmbd,lamd->ab',
                t2_2_lmb.conj(), eris.ovov[kl, ka, km].conj()).conj()
            M_ab += 0.5 * 0.5 * einsum(
                'lmbd,ldma->ab',
                t2_2_lmb.conj(), eris.ovov[kl, kd, km].conj()).conj()
            M_ab -= 0.5 * einsum(
                'lmbd,lamd->ab',
                t2_2_lmb.conj(), eris.ovov[kl, ka, km].conj()).conj()

            t2_2_mlb = t2_2[km, kl, kb]
            M_ab += 0.5 * 0.5 * einsum(
                'mlbd,mdla->ab',
                t2_2_mlb.conj(), eris.ovov[km, kd, kl].conj()).conj()
            M_ab -= 0.5 * 0.5 * einsum(
                'mlbd,ldma->ab',
                t2_2_mlb.conj(), eris.ovov[kl, kd, km].conj()).conj()
            del t2_2_mlb


def _ea_add_mixed_pairs(adc, M_ab, eris, ka):
    """Contract mixed particle-hole pairs with oovv and ovvo."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kb = ka
    t2_1 = adc.t2[0]
    for kn, ke, kd in kpts_helper.loop_kkk(nkpts):

        kl = kconserv[ke, kn, kd]
        km = kconserv[kb, kl, kd]
        pair_nemb = einsum(
            'lned,mlbd->nemb',
            t2_1[kl, kn, ke], t2_1[km, kl, kb].conj())
        M_ab -= 0.5 * einsum(
            'nemb,nmae->ab',
            pair_nemb, eris.oovv[kn, km, ka]).conj()
        M_ab += 0.5 * 2.0 * einsum(
            'nemb,neam->ab',
            pair_nemb, eris.ovvo[kn, ke, ka]).conj()
        M_ab += 0.5 * 2.0 * einsum(
            'nema,nebm->ab',
            pair_nemb, eris.ovvo[kn, ke, kb])
        M_ab -= 0.5 * einsum(
            'nema,nmbe->ab',
            pair_nemb, eris.oovv[kn, km, kb])
        del pair_nemb

        pair_mbne = einsum(
            'nled,lmbd->mbne',
            t2_1[kn, kl, ke], t2_1[kl, km, kb].conj())
        M_ab -= 0.5 * einsum(
            'mbne,nmae->ab',
            pair_mbne, eris.oovv[kn, km, ka]).conj()
        M_ab += 0.5 * 2.0 * einsum(
            'mbne,neam->ab',
            pair_mbne, eris.ovvo[kn, ke, ka]).conj()
        M_ab -= 0.5 * einsum(
            'mane,nmbe->ab',
            pair_mbne, eris.oovv[kn, km, kb])
        M_ab += 0.5 * 2.0 * einsum(
            'mane,nebm->ab',
            pair_mbne, eris.ovvo[kn, ke, kb])
        del pair_mbne

        pair_nemb = einsum(
            'nled,mlbd->nemb',
            t2_1[kn, kl, ke], t2_1[km, kl, kb].conj())
        M_ab += 0.5 * 2.0 * einsum(
            'nemb,nmae->ab',
            pair_nemb, eris.oovv[kn, km, ka]).conj()
        M_ab -= 0.5 * 4.0 * einsum(
            'nemb,neam->ab',
            pair_nemb, eris.ovvo[kn, ke, ka]).conj()
        M_ab += 0.5 * 2.0 * einsum(
            'nema,nmbe->ab',
            pair_nemb, eris.oovv[kn, km, kb])
        M_ab -= 0.5 * 4.0 * einsum(
            'nema,nebm->ab',
            pair_nemb, eris.ovvo[kn, ke, kb])
        del pair_nemb

        pair_nemb = einsum(
            'lned,lmbd->nemb',
            t2_1[kl, kn, ke], t2_1[kl, km, kb].conj())
        M_ab -= 0.5 * einsum(
            'nemb,neam->ab',
            pair_nemb, eris.ovvo[kn, ke, ka]).conj()
        M_ab += 0.5 * 2.0 * einsum(
            'nemb,nmae->ab',
            pair_nemb, eris.oovv[kn, km, ka]).conj()
        M_ab += 0.5 * 2.0 * einsum(
            'nema,nmbe->ab',
            pair_nemb, eris.oovv[kn, km, kb])
        M_ab -= 0.5 * einsum(
            'nema,nebm->ab',
            pair_nemb, eris.ovvo[kn, ke, kb])
        del pair_nemb


def _ea_add_occupied_density(adc, M_ab, eris, ka):
    """Trace out virtual pairs and contract the occupied density."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kb = ka
    t2_1 = adc.t2[0]
    for kn, ke, kd in kpts_helper.loop_kkk(nkpts):
        kl = kconserv[ke, kn, kd]
        km = kconserv[ke, kl, kd]
        density_mn = einsum(
            'lned,mled->mn',
            t2_1[kl, kn, ke], t2_1[km, kl, ke].conj())
        M_ab += 2. * einsum(
            'mn,nmab->ab',
            density_mn, eris.oovv[kn, km, ka]).conj()
        M_ab -= einsum(
            'mn,nbam->ab',
            density_mn, eris.ovvo[kn, kb, ka]).conj()
        del density_mn

        density_mn = einsum(
            'nled,mled->mn',
            t2_1[kn, kl, ke], t2_1[km, kl, ke].conj())
        M_ab -= 4. * einsum(
            'mn,nmab->ab',
            density_mn, eris.oovv[kn, km, ka]).conj()
        M_ab += 2. * einsum(
            'mn,nbam->ab',
            density_mn, eris.ovvo[kn, kb, ka]).conj()
        del density_mn


def _ea_add_virtual_ladder(adc, M_ab, eris, ka):
    """Add the particle ladder and virtual density contractions."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kb = ka
    t2_1 = adc.t2[0]
    for km in range(nkpts):
        for kl in range(nkpts):
            kf = kconserv[km, ka, kl]
            ladder = adc._t2_ladder
            t2_1_mla = t2_1[km, kl, ka]
            M_ab -= 0.5 * 0.25 * einsum(
                'mlaf,mlbf->ab',
                t2_1_mla, ladder[km, kl, kb].conj()).conj()
            M_ab += 0.5 * 0.25 * einsum(
                'mlaf,lmbf->ab',
                t2_1_mla, ladder[kl, km, kb].conj()).conj()
            M_ab += 0.5 * 0.25 * einsum(
                'mlaf,mlfb->ab',
                t2_1_mla, ladder[km, kl, kf].conj()).conj()
            M_ab -= 0.5 * 0.25 * einsum(
                'mlaf,lmfb->ab',
                t2_1_mla, ladder[kl, km, kf].conj()).conj()
            M_ab -= 0.5 * einsum(
                'mlaf,mlbf->ab',
                t2_1_mla, ladder[km, kl, kb].conj()).conj()
            del t2_1_mla

            t2_1_lma = t2_1[kl, km, ka]
            M_ab += 0.5 * 0.25 * einsum(
                'lmaf,mlbf->ab',
                t2_1_lma, ladder[km, kl, kb].conj()).conj()
            M_ab -= 0.5 * 0.25 * einsum(
                'lmaf,lmbf->ab',
                t2_1_lma, ladder[kl, km, kb].conj()).conj()
            M_ab -= 0.5 * 0.25 * einsum(
                'lmaf,mlfb->ab',
                t2_1_lma, ladder[km, kl, kf].conj()).conj()
            M_ab += 0.5 * 0.25 * einsum(
                'lmaf,lmfb->ab',
                t2_1_lma, ladder[kl, km, kf].conj()).conj()
            del t2_1_lma

            kd = kconserv[km, ka, kl]
            t2_1_mlb = t2_1[km, kl, kb]
            M_ab -= 0.5 * 0.25 * einsum(
                'mlad,mlbd->ab',
                ladder[km, kl, ka].conj(), t2_1_mlb)
            M_ab += 0.5 * 0.25 * einsum(
                'lmad,mlbd->ab',
                ladder[kl, km, ka].conj(), t2_1_mlb)
            M_ab -= 0.5 * einsum(
                'mlad,mlbd->ab',
                ladder[km, kl, ka].conj(), t2_1_mlb)

            M_ab += 0.5 * 0.25 * einsum(
                'lmad,mlbd->ab',
                ladder[kl, km, ka].conj(), t2_1_mlb)
            M_ab -= 0.5 * 0.25 * einsum(
                'mlad,mlbd->ab',
                ladder[km, kl, ka].conj(), t2_1_mlb)
            del t2_1_mlb

            t2_1_lmb = t2_1[kl, km, kb]
            M_ab += 0.5 * 0.25 * einsum(
                'mlad,lmbd->ab',
                ladder[km, kl, ka].conj(), t2_1_lmb)
            M_ab -= 0.5 * 0.25 * einsum(
                'lmad,lmbd->ab',
                ladder[kl, km, ka].conj(), t2_1_lmb)

            M_ab -= 0.5 * 0.25 * einsum(
                'lmad,lmbd->ab',
                ladder[kl, km, ka].conj(), t2_1_lmb)
            M_ab += 0.5 * 0.25 * einsum(
                'mlad,lmbd->ab',
                ladder[km, kl, ka].conj(), t2_1_lmb)
            del ladder
            del t2_1_lmb

            for kd in range(nkpts):
                kf = kconserv[km, kd, kl]
                ke = kconserv[kb, ka, kf]
                temp_t2_vv_1 = einsum(
                    'mldf,mled->ef',
                    t2_1[km, kl, kd], t2_1[km, kl, ke].conj())
                temp_t2_vv_2 = einsum(
                    'mldf,lmed->ef',
                    t2_1[km, kl, kd], t2_1[kl, km, ke].conj())
                temp_t2_vv_3 = einsum(
                    'lmdf,mled->ef',
                    t2_1[kl, km, kd], t2_1[km, kl, ke].conj())
                temp_t2_vv_4 = einsum(
                    'lmdf,lmed->ef',
                    t2_1[kl, km, kd], t2_1[kl, km, ke].conj())
                temp_t2_vv_5 = einsum(
                    'mlfd,mled->ef',
                    t2_1[km, kl, kf], t2_1[km, kl, ke].conj())
                # The same virtual density multiplies both ERI
                # orderings for all three integral backends.
                density = (temp_t2_vv_2 + temp_t2_vv_3
                           - temp_t2_vv_1 - temp_t2_vv_4
                           + 2 * temp_t2_vv_5)
                _ea_add_virtual_density(
                    adc, M_ab, eris, density, ka, ke)


def _ea_add_virtual_density(adc, target, eris, density, ka, ke):
    """Contract the ADC(3) virtual density into one particle block.

    The external momenta coincide, as do the density momenta. Read
    one virtual slice at a time for disk and density-fitted integrals.
    Both contributions are conjugated into the outgoing-row convention.
    """
    incore = isinstance(eris.vvvv, np.ndarray)
    chunk = adc.nvir if incore else min(adc.chunk_size, adc.nvir)
    for start in range(0, adc.nvir, chunk):
        rows = slice(start, start + chunk)
        if eris.vvvv is None:
            direct = _ChemistsERIs.vvvv_df(
                eris.Lvv[ka, ka], eris.Lvv[ke, ke], start, chunk)
            direct /= adc.nkpts
        else:
            direct = eris.vvvv[ka, ke, ka, rows]
        target[rows] += einsum('ef,aebf->ab', density, direct).conj()
        del direct
        if eris.vvvv is None:
            exchange = _ChemistsERIs.vvvv_df(
                eris.Lvv[ka, ke], eris.Lvv[ke, ka], start, chunk)
            exchange /= adc.nkpts
        else:
            exchange = eris.vvvv[ka, ke, ke, rows]
        target[rows] -= 0.5 * einsum(
            'ef,aefb->ab', density, exchange).conj()
        del exchange


# EA matrix action


def apply_ea_adc2_terms(context, kb, kd, r1, r2, sigma1, sigma2):
    """Accumulate the lowest-order EA singles–doubles coupling."""
    contract = context.einsum
    ka = np.full_like(kb, context.kshift)
    ki = context.kconserv[kb, ka, kd]
    direct = context.gather('ovvv', (ki, kd, ka))
    exchange = context.gather('ovvv', (ki, kb, ka)).swapaxes(2, 4)
    sigma1 += contract(
        'tidab,tibd->a', (2 * direct - exchange).conj(), r2[ki, kb])
    e_occ, e_vir = context.data['eo'], context.data['ev']
    energy_gap = (e_vir[kb, None, :, None] + e_vir[kd, None, None, :]
                  - e_occ[ki, :, None, None])
    sigma2[ki, kb] = energy_gap * r2[ki, kb] + contract(
        'tidab,a->tibd', direct, r1)


def apply_ea_doubles_interaction(context, kx, ky, kj, r2, sigma2):
    """Apply the first-order doubles interaction."""
    contract, conserve = context.einsum, context.kconserv
    ki = conserve[ky, context.kshift, kx]
    kw = conserve[kx, kj, ky]
    ladder = context.gather('vvvv', (kx, ky, kw))
    block = contract('txywz,tiwz->tixy', ladder.conj(), r2[ki, kw])
    kz = conserve[ky, ki, kj]
    ovvo = context.gather('ovvo', (ki, ky, kz))
    block -= contract('tiyzj,tjzx->tixy', ovvo, r2[kj, kz])
    block += 2 * contract('tiyzj,tjxz->tixy', ovvo, r2[kj, kx])
    block -= contract(
        'tijzy,tjxz->tixy',
        context.gather('oovv', (ki, kj, kz)), r2[kj, kx])
    kz = conserve[kj, ki, kx]
    block -= contract(
        'tijzx,tjzy->tixy',
        context.gather('oovv', (ki, kj, kz)), r2[kj, kz])
    np.add.at(sigma2, (ki, kx), block)


def apply_ea_third_order_coupling(context, kx, ky, kh,
                                  r1, r2, sigma1, sigma2):
    """Apply the ADC(3) corrections to the singles–doubles coupling."""
    contract, conserve = context.einsum, context.kconserv
    ki = conserve[ky, context.kshift, kx]
    km = conserve[kx, kh, ky]
    ka = conserve[km, ki, kh]
    direct = context.gather('t2_1', (kh, km, kx))
    exchange = context.gather('t2_1', (km, kh, kx)).swapaxes(1, 2)
    r2_diff = r2[ki, kx] - r2[ki, ky].swapaxes(2, 3)
    pair = contract('thmxy,tixy->tihm', direct, r2[ki, kx])
    antisym = 0.25 * contract(
        'thmxy,tixy->tihm', direct - exchange, r2_diff)
    ovoo = context.gather('ovoo', (kh, ka, km))
    sigma1 += contract('tihm,thami->a', pair + antisym, ovoo)
    sigma1 -= contract(
        'tihm,tmahi->a', antisym, context.gather('ovoo', (km, ka, kh)))
    occupied = contract('a,thami->thmi', r1, ovoo.conj())
    block = contract('thmi,thmxy->tixy', occupied, direct.conj())

    # Group contributions with the same virtual pair after relabeling x,y.
    kd = conserve[ki, ky, kh]
    ka = conserve[kx, kd, kh]
    t2_block = context.gather('t2_1', (ki, kh, ky))
    swapped = context.gather('t2_1', (kh, ki, ky))
    t2_diff = t2_block - swapped.swapaxes(1, 2)
    mixed = contract('tihyd,tixy->thxd', t2_diff, r2_diff)
    mixed += contract(
        'thidy,tixy->thxd',
        context.gather('t2_1', (kh, ki, kd)), r2[ki, kx])
    forward = contract('tihyd,tixy->thxd', t2_diff, r2[ki, kx])
    forward += contract('tihyd,tixy->thxd', t2_block, r2_diff)
    reverse = contract(
        'tihdy,tiyx->thxd',
        context.gather('t2_1', (ki, kh, kd)), r2[ki, ky])
    reverse += contract('thiyd,tiyx->thxd', swapped, r2[ki, ky])
    ovvv = context.gather('ovvv', (kh, kd, kx))
    exchange = context.gather('ovvv', (kh, ka, kx))
    sigma1 += contract('thxd,thdxa->a', mixed + forward, ovvv)
    sigma1 -= contract('thxd,thaxd->a', mixed + 0.5 * reverse, exchange)

    # Conjugate ground tensors only. The action is linear in r1.
    left = contract('thdxa,a->thxd', ovvv.conj(), r1)
    right = contract('thaxd,a->thxd', exchange.conj(), r1)
    t2_block = context.gather('t2_1', (kh, ki, kd))
    block += contract('thxd,thidy->tixy', left - right, t2_block.conj())
    t2_diff = (context.gather('t2_1', (ki, kh, ky))
               - context.gather('t2_1', (ki, kh, kd)).swapaxes(3, 4))
    block += contract('thxd,tihyd->tixy', left, t2_diff.conj())
    kd = conserve[kh, context.kshift, ky]
    ka = conserve[ky, kd, kh]
    other = context.gather('ovvv', (kh, ka, ky))
    right = contract('thayd,a->thyd', other.conj(), r1)
    t2_block = context.gather('t2_1', (kh, ki, kx))
    block -= contract('thyd,thixd->tixy', right, t2_block.conj())
    np.add.at(sigma2, (ki, kx), block)


def apply_ea_streamed_terms(adc, eris, kshift, r1, r2,
                            sigma1, sigma2, method):
    """Add the matrix-vector terms using bounded integral blocks."""
    _ea_apply_streamed_adc2_terms(adc, eris, kshift, r1, r2, sigma1, sigma2)
    if method in ('adc(2)-x', 'adc(3)'):
        _ea_apply_streamed_doubles_interaction(adc, eris, kshift, r2, sigma2)
    if method == 'adc(3)':
        _ea_apply_ovoo(adc, eris, kshift, r1, r2, sigma1, sigma2)
        _ea_ovvv_to_singles_kw(adc, eris, kshift, r2, sigma1)
        _ea_ovvv_to_singles_kz(adc, eris, kshift, r2, sigma1)
        _ea_ovvv_to_doubles(adc, eris, kshift, r1, sigma2)


def _ea_apply_streamed_adc2_terms(adc, eris, kshift, r1, r2,
                                  sigma1, sigma2):
    """Add ADC(2) couplings and the independent doubles energies."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    e_occ, e_vir = adc.e_occ, adc.e_vir
    for kb in range(nkpts):
        for kc in range(nkpts):
            ki = kconserv[kb, kshift, kc]
            if eris.ovvv is None:
                chunk_size = min(adc.chunk_size, nocc)
                a = 0
                for p in range(0, nocc, chunk_size):
                    eris_ovvv = (_ChemistsERIs.ovvv_df(
                        eris.Lov[ki, kc],
                        eris.Lvv[kshift, kb],
                        p,
                        chunk_size).reshape(-1, nvir, nvir, nvir) /
                        nkpts)
                    k = eris_ovvv.shape[0]
                    sigma1 += 2. * einsum(
                        'icab,ibc->a',
                        eris_ovvv.conj(), r2[ki, kb, a:a + k])
                    sigma2[ki, kb, a:a + k] += einsum(
                        'icab,a->ibc',
                        eris_ovvv, r1)
                    del eris_ovvv

                    eris_ovvv = (_ChemistsERIs.ovvv_df(
                        eris.Lov[ki, kb],
                        eris.Lvv[kshift, kc],
                        p,
                        chunk_size).reshape(-1, nvir, nvir, nvir) /
                        nkpts)
                    sigma1 -= einsum(
                        'ibac,ibc->a',
                        eris_ovvv.conj(), r2[ki, kb, a:a + k])
                    del eris_ovvv
                    a += k
            else:
                direct = eris.ovvv[ki, kc, kshift]
                exchange = eris.ovvv[ki, kb, kshift]
                sigma1 += 2 * einsum(
                    'icab,ibc->a',
                    direct.conj(), r2[ki, kb])
                sigma1 -= einsum(
                    'ibac,ibc->a',
                    exchange.conj(), r2[ki, kb])
                sigma2[ki, kb] += einsum('icab,a->ibc', direct, r1)

            # Apply the independent-orbital energies to the EA doubles.
            sigma2[ki, kb] -= einsum('i,ibc->ibc', e_occ[ki], r2[ki, kb])
            sigma2[ki, kb] += einsum('b,ibc->ibc', e_vir[kb], r2[ki, kb])
            sigma2[ki, kb] += einsum('c,ibc->ibc', e_vir[kc], r2[ki, kb])


def _ea_apply_streamed_doubles_interaction(adc, eris, kshift, r2, sigma2):
    """Add the doubles interactions shared by ADC(2)-x and ADC(3)."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    eris_oovv = eris.oovv
    eris_ovvo = eris.ovvo

    for kx in range(nkpts):
        for ky in range(nkpts):
            ki = kconserv[ky, kshift, kx]
            for kz in range(nkpts):
                kw = kconserv[kx, kz, ky]

                if isinstance(eris.vvvv, np.ndarray):
                    eris_vvvv = eris.vvvv.reshape(
                        nkpts,
                        nkpts,
                        nkpts,
                        nvir * nvir,
                        nvir * nvir)
                    r2_1 = r2.reshape(
                        nkpts, nkpts, nocc, nvir * nvir)
                    sigma2[ki, kx] += np.dot(
                        r2_1[ki, kw],
                        eris_vvvv[kx, ky, kw].T.conj(),
                    ).reshape(nocc, nvir, nvir)
                elif eris.vvvv is None:
                    sigma2[ki, kx] += contract_ea_virtual_ladder(
                        adc, r2[ki, kw], eris.Lvv, kx, ky, kw)
                else:
                    sigma2[ki, kx] += contract_ea_virtual_ladder(
                        adc, r2[ki, kw], eris.vvvv, kx, ky, kw)
            for kj in range(nkpts):
                kz = kconserv[ky, ki, kj]
                sigma2[ki, kx] -= 0.5 * einsum(
                    'iyzj,jzx->ixy',
                    eris_ovvo[ki, ky, kz], r2[kj, kz])
                sigma2[ki, kx] += einsum(
                    'iyzj,jxz->ixy',
                    eris_ovvo[ki, ky, kz], r2[kj, kx])
                sigma2[ki, kx] -= 0.5 * einsum(
                    'ijzy,jxz->ixy',
                    eris_oovv[ki, kj, kz], r2[kj, kx])

                kz = kconserv[kj, ki, kx]
                sigma2[ki, kx] -= 0.5 * einsum(
                    'ijzx,jzy->ixy',
                    eris_oovv[ki, kj, kz], r2[kj, kz])

                kw = kconserv[kj, ki, kx]
                sigma2[ki, kx] -= 0.5 * einsum(
                    'ijwx,jwy->ixy',
                    eris_oovv[ki, kj, kw], r2[kj, kw])

                kw = kconserv[kj, ki, ky]
                sigma2[ki, kx] -= 0.5 * einsum(
                    'ijwy,jxw->ixy',
                    eris_oovv[ki, kj, kw], r2[kj, kx])
                sigma2[ki, kx] += einsum(
                    'iywj,jxw->ixy',
                    eris_ovvo[ki, ky, kw], r2[kj, kx])
                sigma2[ki, kx] -= 0.5 * einsum(
                    'iywj,jwx->ixy',
                    eris_ovvo[ki, ky, kw], r2[kj, kw])


def _ea_apply_ovoo(adc, eris, kshift, r1, r2, sigma1, sigma2):
    """Apply the occupied-pair terms in both coupling directions."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    t2_1 = adc.t2[0]
    eris_ovoo = eris.ovoo
    for kz in range(nkpts):
        for kw in range(nkpts):
            kj = kconserv[kw, kshift, kz]

            for kl in range(nkpts):
                km = kconserv[kw, kl, kz]
                t2_1_lmz = t2_1[kl, km, kz]
                ka = kconserv[km, kj, kl]
                temp_1 = einsum(
                    'lmzw,jzw->jlm',
                    t2_1_lmz, r2[kj, kz])
                temp = 0.25 * einsum(
                    'lmzw,jzw->jlm',
                    t2_1_lmz, r2[kj, kz])
                temp -= 0.25 * einsum(
                    'lmzw,jwz->jlm',
                    t2_1_lmz, r2[kj, kw])
                del t2_1_lmz

                t2_1_mlz = t2_1[km, kl, kz]
                temp -= 0.25 * einsum(
                    'mlzw,jzw->jlm',
                    t2_1_mlz, r2[kj, kz])
                temp += 0.25 * einsum(
                    'mlzw,jwz->jlm',
                    t2_1_mlz, r2[kj, kw])
                del t2_1_mlz

                sigma1 += einsum(
                    'jlm,lamj->a',
                    temp, eris_ovoo[kl, ka, km])
                sigma1 -= einsum(
                    'jlm,malj->a',
                    temp, eris_ovoo[km, ka, kl])
                sigma1 += einsum(
                    'jlm,lamj->a',
                    temp_1, eris_ovoo[kl, ka, km])

                del temp
                del temp_1

    for kx in range(nkpts):
        for ky in range(nkpts):
            ki = kconserv[ky, kshift, kx]
            for kl in range(nkpts):
                km = kconserv[kx, kl, ky]
                kb = kconserv[km, ki, kl]
                temp = einsum(
                    'b,lbmi->lmi',
                    r1, eris_ovoo[kl, kb, km].conj())
                sigma2[ki, kx] += einsum(
                    'lmi,lmxy->ixy',
                    temp, t2_1[kl, km, kx].conj())
                del temp


def _ea_ovvv_to_singles_kw(adc, eris, kshift, r2, sigma1):
    """Pair the virtual momentum kw of r2 with the doubles amplitudes."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    t2_1 = adc.t2[0]
    for kz in range(nkpts):
        for kw in range(nkpts):
            kj = kconserv[kz, kshift, kw]
            for kl in range(nkpts):
                kd = kconserv[kj, kw, kl]
                t2_1_jlw = t2_1[kj, kl, kw]

                temp_s_a = einsum(
                    'jlwd,jzw->lzd',
                    t2_1_jlw, r2[kj, kz])
                temp_s_a -= einsum(
                    'jlwd,jwz->lzd',
                    t2_1_jlw, r2[kj, kw])

                temp_t2_r2_1 = einsum(
                    'jlwd,jzw->lzd',
                    t2_1_jlw, r2[kj, kz])
                temp_t2_r2_1 -= einsum(
                    'jlwd,jwz->lzd',
                    t2_1_jlw, r2[kj, kw])
                temp_t2_r2_1 += einsum(
                    'jlwd,jzw->lzd',
                    t2_1_jlw, r2[kj, kz])
                del t2_1_jlw

                t2_1_ljw = t2_1[kl, kj, kw]
                temp_s_a -= einsum(
                    'ljwd,jzw->lzd',
                    t2_1_ljw, r2[kj, kz])
                temp_s_a += einsum(
                    'ljwd,jwz->lzd',
                    t2_1_ljw, r2[kj, kw])
                temp_s_a += einsum(
                    'ljdw,jzw->lzd',
                    t2_1[kl, kj, kd], r2[kj, kz])

                temp_t2_r2_1 -= einsum(
                    'ljwd,jzw->lzd',
                    t2_1_ljw, r2[kj, kz])
                del t2_1_ljw
                temp_t2_r2_4 = einsum(
                    'jldw,jwz->lzd',
                    t2_1[kj, kl, kd], r2[kj, kw])

                if eris.ovvv is None:
                    chunk_size = min(adc.chunk_size, nocc)
                    a = 0
                    for p in range(0, nocc, chunk_size):
                        ka = kconserv[kz, kd, kl]
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, kd],
                            eris.Lvv[kz, ka],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        k = eris_ovvv.shape[0]

                        sigma1 += 0.5 * einsum(
                            'lzd,ldza->a',
                            temp_s_a[a:a + k], eris_ovvv)
                        sigma1 += 0.5 * einsum(
                            'lzd,ldza->a',
                            temp_t2_r2_1[a:a + k], eris_ovvv)
                        del eris_ovvv

                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, ka],
                            eris.Lvv[kz, kd],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        sigma1 -= 0.5 * einsum(
                            'lzd,lazd->a',
                            temp_s_a[a:a + k], eris_ovvv)
                        sigma1 -= 0.5 * einsum(
                            'lzd,lazd->a',
                            temp_t2_r2_4[a:a + k], eris_ovvv)
                        del eris_ovvv
                        a += k
                else:
                    ka = kconserv[kz, kd, kl]
                    eris_ovvv = eris.ovvv
                    sigma1 += 0.5 * einsum(
                        'lzd,ldza->a',
                        temp_s_a, eris_ovvv[kl, kd, kz])
                    sigma1 += 0.5 * einsum(
                        'lzd,ldza->a',
                        temp_t2_r2_1, eris_ovvv[kl, kd, kz])

                    sigma1 -= 0.5 * einsum(
                        'lzd,lazd->a',
                        temp_s_a, eris_ovvv[kl, ka, kz])
                    sigma1 -= 0.5 * einsum(
                        'lzd,lazd->a',
                        temp_t2_r2_4, eris_ovvv[kl, ka, kz])
                    del eris_ovvv
                del temp_s_a
                del temp_t2_r2_1
                del temp_t2_r2_4


def _ea_ovvv_to_singles_kz(adc, eris, kshift, r2, sigma1):
    """Pair the virtual momentum kz of r2 with the doubles amplitudes."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    t2_1 = adc.t2[0]
    for kz in range(nkpts):
        for kw in range(nkpts):
            kj = kconserv[kz, kshift, kw]
            for kl in range(nkpts):
                kd = kconserv[kj, kz, kl]
                t2_1_jlz = t2_1[kj, kl, kz]

                temp_s_a_1 = -einsum(
                    'jlzd,jwz->lwd',
                    t2_1_jlz, r2[kj, kw])
                temp_s_a_1 += einsum(
                    'jlzd,jzw->lwd',
                    t2_1_jlz, r2[kj, kz])
                temp_t2_r2_2 = -einsum(
                    'jlzd,jwz->lwd',
                    t2_1_jlz, r2[kj, kw])
                temp_t2_r2_2 += einsum(
                    'jlzd,jzw->lwd',
                    t2_1_jlz, r2[kj, kz])
                temp_t2_r2_2 -= einsum(
                    'jlzd,jwz->lwd',
                    t2_1_jlz, r2[kj, kw])
                del t2_1_jlz

                t2_1_ljz = t2_1[kl, kj, kz]
                temp_s_a_1 += einsum(
                    'ljzd,jwz->lwd',
                    t2_1_ljz, r2[kj, kw])
                temp_s_a_1 -= einsum(
                    'ljzd,jzw->lwd',
                    t2_1_ljz, r2[kj, kz])
                temp_s_a_1 -= einsum(
                    'ljdz,jwz->lwd',
                    t2_1[kl, kj, kd], r2[kj, kw])

                temp_t2_r2_2 += einsum(
                    'ljzd,jwz->lwd',
                    t2_1_ljz, r2[kj, kw])

                temp_t2_r2_3 = -einsum(
                    'ljzd,jzw->lwd',
                    t2_1_ljz, r2[kj, kz])
                del t2_1_ljz

                if eris.ovvv is None:
                    chunk_size = min(adc.chunk_size, nocc)
                    a = 0
                    for p in range(0, nocc, chunk_size):

                        ka = kconserv[kw, kd, kl]
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, kd],
                            eris.Lvv[kw, ka],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        k = eris_ovvv.shape[0]
                        sigma1 -= 0.5 * einsum(
                            'lwd,ldwa->a',
                            temp_s_a_1[a:a + k], eris_ovvv)
                        sigma1 -= 0.5 * einsum(
                            'lwd,ldwa->a',
                            temp_t2_r2_2[a:a + k], eris_ovvv)
                        del eris_ovvv

                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, ka],
                            eris.Lvv[kw, kd],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        sigma1 += 0.5 * einsum(
                            'lwd,lawd->a',
                            temp_s_a_1[a:a + k], eris_ovvv)
                        sigma1 += 0.5 * einsum(
                            'lwd,lawd->a',
                            temp_t2_r2_3[a:a + k], eris_ovvv)
                        del eris_ovvv
                        a += k

                else:
                    ka = kconserv[kw, kd, kl]
                    eris_ovvv = eris.ovvv
                    sigma1 -= 0.5 * einsum(
                        'lwd,ldwa->a',
                        temp_s_a_1, eris_ovvv[kl, kd, kw])
                    sigma1 += 0.5 * einsum(
                        'lwd,lawd->a',
                        temp_s_a_1, eris_ovvv[kl, ka, kw])

                    sigma1 -= 0.5 * einsum(
                        'lwd,ldwa->a',
                        temp_t2_r2_2, eris_ovvv[kl, kd, kw])
                    sigma1 += 0.5 * einsum(
                        'lwd,lawd->a',
                        temp_t2_r2_3, eris_ovvv[kl, ka, kw])
                    del eris_ovvv

                del temp_s_a_1
                del temp_t2_r2_2
                del temp_t2_r2_3


def _ea_ovvv_to_doubles(adc, eris, kshift, r1, sigma2):
    """Contract r1 with conjugated ovvv before updating doubles."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    nocc, nvir = adc.nocc, adc.nvir
    t2_1 = adc.t2[0]
    for kx in range(nkpts):
        for ky in range(nkpts):
            ki = kconserv[ky, kshift, kx]
            for kl in range(nkpts):
                temp = np.zeros(
                    (nocc, nvir, nvir), dtype=np.complex128)
                # Only the integrals and amplitudes are
                # conjugated. The trial vector enters linearly.
                temp_1_1 = np.zeros(
                    (nocc, nvir, nvir), dtype=np.complex128)
                temp_2_1 = np.zeros(
                    (nocc, nvir, nvir), dtype=np.complex128)
                if eris.ovvv is None:
                    chunk_size = min(adc.chunk_size, nocc)
                    a = 0
                    for p in range(0, nocc, chunk_size):
                        kd = kconserv[kl, kshift, kx]
                        kb = kconserv[kl, kd, kx]

                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, kd],
                            eris.Lvv[kx, kb],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        k = eris_ovvv.shape[0]
                        temp_1_1[a:a + k] += einsum(
                            'ldxb,b->lxd',
                            eris_ovvv.conj(), r1)
                        temp_2_1[a:a + k] += einsum(
                            'ldxb,b->lxd',
                            eris_ovvv.conj(), r1)
                        del eris_ovvv

                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, kb],
                            eris.Lvv[kx, kd],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        temp_1_1[a:a + k] -= einsum(
                            'lbxd,b->lxd',
                            eris_ovvv.conj(), r1)
                        del eris_ovvv

                        kd = kconserv[kl, kshift, ky]
                        kb = kconserv[ky, kd, kl]
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kl, kb],
                            eris.Lvv[ky, kd],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        temp[a:a + k] -= einsum(
                            'lbyd,b->lyd',
                            eris_ovvv.conj(), r1)
                        del eris_ovvv
                        a += k
                else:
                    kd = kconserv[ki, ky, kl]
                    kb = kconserv[kl, kd, kx]
                    eris_ovvv = eris.ovvv
                    temp_1_1 += einsum(
                        'ldxb,b->lxd',
                        eris_ovvv[kl, kd, kx].conj(), r1)
                    temp_1_1 -= einsum(
                        'lbxd,b->lxd',
                        eris_ovvv[kl, kb, kx].conj(), r1)
                    temp_2_1 += einsum(
                        'ldxb,b->lxd',
                        eris_ovvv[kl, kd, kx].conj(), r1)

                    kd = kconserv[kl, kshift, ky]
                    kb = kconserv[ky, kd, kl]
                    temp -= einsum(
                        'lbyd,b->lyd',
                        eris_ovvv[kl, kb, ky].conj(), r1)
                    del eris_ovvv

                kd = kconserv[kl, ky, ki]
                sigma2[ki, kx] += einsum(
                    'lxd,lidy->ixy',
                    temp_1_1, t2_1[kl, ki, kd].conj())
                sigma2[ki, kx] += einsum(
                    'lxd,ilyd->ixy',
                    temp_2_1, t2_1[ki, kl, ky].conj())
                sigma2[ki, kx] -= einsum(
                    'lxd,ildy->ixy',
                    temp_2_1, t2_1[ki, kl, kd].conj())

                kd = kconserv[kl, kx, ki]
                sigma2[ki, kx] += einsum(
                    'lyd,lixd->ixy',
                    temp, t2_1[kl, ki, kx].conj())
                del temp
                del temp_1_1
                del temp_2_1


def contract_ea_virtual_ladder(adc, r2, vvvv, ka, kb, kc):
    """Contract a 2p1h vector with the virtual ladder in memory-sized tiles."""
    nocc = r2.shape[0]
    nvir = r2.shape[1]
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv

    kd = kconserv[ka, kc, kb]
    r2 = np.ascontiguousarray(r2.reshape(nocc, -1))
    r2_vvvv = np.empty(
        (nvir, nvir, nocc), dtype=np.result_type(r2, adc.mo_coeff[0]))

    chunk_size = min(adc.chunk_size, nvir)

    # Stream the leading virtual axis from either DF factors or disk.
    use_factors = isinstance(vvvv, np.ndarray) and vvvv.ndim == 5
    if use_factors:
        vv1 = vvvv[ka, kc]
        vv2 = vvvv[kb, kd]
    for start in range(0, nvir, chunk_size):
        rows = slice(start, start + chunk_size)
        if use_factors:
            block = _ChemistsERIs.vvvv_df(vv1, vv2, start, chunk_size)
            block /= nkpts
        else:
            block = vvvv[ka, kb, kc, rows]
        pairs = block.reshape(-1, nvir * nvir)
        del block
        r2_vvvv[rows] = np.dot(pairs.conj(), r2.T).reshape(-1, nvir, nocc)
        del pairs

    r2_vvvv = np.ascontiguousarray(r2_vvvv.transpose(2, 0, 1))

    return r2_vvvv


# EA transition moments


def ea_transition_orbital(adc, orb, kshift):
    """Build one EA transition row for the active MO at kshift."""
    nkpts, nocc = adc.nkpts, adc.nocc
    t2_1 = adc.t2[0]
    # ADC(3) and full ADC(2)-x transitions include second-order doubles.
    orders = 2 if adc._needs_t2_2 else 1
    T1 = np.zeros(adc.singles_shape, dtype=np.complex128)
    T2 = np.zeros(adc.doubles_shape, dtype=np.complex128)

    if orb < nocc:
        if not adc.approx_trans_moments or adc.method == 'adc(3)':
            t1_2 = adc.t1[0]
            T1 -= t1_2[kshift][orb, :]

        for kj in range(nkpts):
            for ka in range(nkpts):
                kb = adc.khelper.kconserv[kj, ka, kshift]
                ki = adc.khelper.kconserv[ka, kj, kb]

                for doubles in adc.t2[:orders]:
                    block = doubles[ki, kj, ka].transpose(1, 0, 2, 3)
                    T2[kj, ka] -= block[:, orb]
    else:
        T1[orb - nocc] = 1.0
        for kk in range(nkpts):
            for kc in range(nkpts):
                kl = adc.khelper.kconserv[kc, kk, kshift]
                ka = kshift
                T1 -= 0.25 * einsum(
                    'klc,klac->a',
                    t2_1[kk, kl, kshift][:, :, orb - nocc, :],
                    t2_1[kk, kl, ka].conj())
                T1 -= 0.25 * einsum(
                    'lkc,lkac->a',
                    t2_1[kl, kk, kshift][:, :, orb - nocc, :],
                    t2_1[kl, kk, ka].conj())

                T1 -= 0.25 * einsum(
                    'klc,klac->a',
                    t2_1[kk, kl, kshift][:, :, orb - nocc, :],
                    t2_1[kk, kl, ka].conj())
                T1 += 0.25 * einsum(
                    'lkc,klac->a',
                    t2_1[kl, kk, kshift][:, :, orb - nocc, :],
                    t2_1[kk, kl, ka].conj())
                T1 += 0.25 * einsum(
                    'klc,lkac->a',
                    t2_1[kk, kl, kshift][:, :, orb - nocc, :],
                    t2_1[kl, kk, ka].conj())
                T1 -= 0.25 * einsum(
                    'lkc,lkac->a',
                    t2_1[kl, kk, kshift][:, :, orb - nocc, :],
                    t2_1[kl, kk, ka].conj())

    if adc.method == 'adc(3)':
        _ea_add_third_order_transition(adc, T1, orb, kshift)
    if orb >= nocc:
        # Project from the configuration column onto the orbital row.
        T1 = T1.conj()
    # Include exchange of the two particles in the spin-adapted row.
    row = np.empty(adc.vector_size(), dtype=T2.dtype)
    row[:adc.n_singles] = T1
    output = row[adc.n_singles:].reshape(adc.doubles_shape)
    partners = adc.khelper.kconserv[kshift]
    for ki, ka in np.ndindex(T2.shape[:2]):
        kb = partners[ka, ki]
        output[ki, ka] = (
            2 * T2[ki, ka]
            - T2[ki, kb].swapaxes(1, 2))
    return row


def _ea_add_third_order_transition(adc, T1, orb, kshift):
    """Add third-order singles terms for one transition orbital."""
    nkpts, nocc = adc.nkpts, adc.nocc
    t1_2 = adc.t1[0]
    t2_1, t2_2 = adc.t2[:2]
    if orb < nocc:
        # The internal particle and hole in t1 share momentum.
        for kk in range(nkpts):
            singles = t1_2[kk].conj()
            T1 += 0.5 * einsum(
                'kac,kc->a',
                t2_1[kk, kshift, kshift][:, orb, :, :], singles)
            T1 -= einsum(
                'kac,kc->a',
                t2_1[kshift, kk, kshift][orb, :, :, :], singles)

    else:
        for kk in range(nkpts):
            for kc in range(nkpts):
                kl = adc.khelper.kconserv[kc, kk, kshift]
                ka = kshift

                T1 -= 0.25 * einsum(
                    'klc,klac->a',
                    t2_1[kk, kl, kshift][:, :, orb - nocc, :],
                    t2_2[kk, kl, ka].conj())
                T1 -= 0.25 * einsum(
                    'lkc,lkac->a',
                    t2_1[kl, kk, kshift][:, :, orb - nocc, :],
                    t2_2[kl, kk, ka].conj())
                T1 -= 0.25 * einsum(
                    'klc,klac->a',
                    t2_1[kk, kl, kshift][:, :, orb - nocc, :],
                    t2_2[kk, kl, ka].conj())
                T1 += 0.25 * einsum(
                    'klc,lkac->a',
                    t2_1[kk, kl, kshift][:, :, orb - nocc, :],
                    t2_2[kl, kk, ka].conj())
                T1 += 0.25 * einsum(
                    'lkc,klac->a',
                    t2_1[kl, kk, kshift][:, :, orb - nocc, :],
                    t2_2[kk, kl, ka].conj())
                T1 -= 0.25 * einsum(
                    'lkc,lkac->a',
                    t2_1[kl, kk, kshift][:, :, orb - nocc, :],
                    t2_2[kl, kk, ka].conj())

                T1 -= 0.25 * einsum(
                    'klac,klc->a',
                    t2_1[kk, kl, ka].conj(),
                    t2_2[kk, kl, kshift][:, :, orb - nocc, :])
                T1 -= 0.25 * einsum(
                    'lkac,lkc->a',
                    t2_1[kl, kk, ka].conj(),
                    t2_2[kl, kk, kshift][:, :, orb - nocc, :])
                T1 -= 0.25 * einsum(
                    'klac,klc->a',
                    t2_1[kk, kl, ka].conj(),
                    t2_2[kk, kl, kshift][:, :, orb - nocc, :])
                T1 += 0.25 * einsum(
                    'klac,lkc->a',
                    t2_1[kk, kl, ka].conj(),
                    t2_2[kl, kk, kshift][:, :, orb - nocc, :])
                T1 += 0.25 * einsum(
                    'lkac,klc->a',
                    t2_1[kl, kk, ka].conj(),
                    t2_2[kk, kl, kshift][:, :, orb - nocc, :])
                T1 -= 0.25 * einsum(
                    'lkac,lkc->a',
                    t2_1[kl, kk, ka].conj(),
                    t2_2[kl, kk, kshift][:, :, orb - nocc, :])


# EE singles matrix


def add_ee_singles_second_order(self, eris, kshift=0, M=None,
                                corrections=None):
    """Accumulate the second-order particle–hole matrix."""
    nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
    kconserv = self.khelper.kconserv
    ka_by_ki, _, _ = self._momentum_maps(kshift)
    # o->occupied, v->virtual, eris.ovov in chemical notation
    t2, ovov = self.t2[0], eris.ovov
    M_ph = M
    if M_ph is None:
        M_ph = np.zeros(self._singles_ham_shape, dtype=t2.dtype)

    # Batch the internal momentum sum when the full operands fit.
    if self._can_batch_ee_singles():
        t2, ovov = np.asarray(t2), np.asarray(ovov)
        if corrections is None:
            corrections = ee_singles_one_body_corrections(
                self, t2, ovov)
        occupied, virtual = corrections
        k = np.arange(len(ka_by_ki))
        direct = ovov[k, ka_by_ki, :]
        exchange = ovov[:, ka_by_ki, k].transpose(1, 0, 4, 3, 2, 5)
        integrals = direct - 0.5 * exchange
        for ki, kd in enumerate(ka_by_ki):
            amp = 2 * t2[ki, :, kd] - t2[:, ki, kd].swapaxes(1, 2)
            block = np.einsum('xIiDa,yxLAia->yIDLA', amp, integrals)
            M_ph[ki] += block
            M_ph[:, ki] += block.conj().transpose(0, 3, 4, 1, 2)

            occ_view = np.einsum('IDLD->ILD', M_ph[ki, ki])
            vir_view = np.einsum('IDIA->IDA', M_ph[ki, ki])
            occ_view += occupied[ki, :, :, None]
            vir_view += virtual[kd]
        return M_ph

    # Otherwise read one integral block at a time.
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


def add_ee_singles_third_order(self, eris, kshift=0, M=None):
    """Accumulate the third-order particle–hole matrix."""
    M_ph = M
    if M_ph is None:
        M_ph = np.zeros(self._singles_ham_shape, dtype=self.t2[0].dtype)
    context = EEContractions(self, eris, kshift)
    terms = EE_SINGLES_3['ss']
    workspace = (self.max_memory - lib.current_memory()[0]) * 1e6
    if 1600 * max(self.nocc, self.nvir)**4 < workspace:
        # IL leaves the particle unchanged. DA leaves the hole unchanged.
        # Evaluate these one-body terms separately and add them on the
        # corresponding spectator diagonals.
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        occupied = np.zeros((nkpts, nocc, nocc), dtype=M_ph.dtype)
        virtual = np.zeros((nkpts, nvir, nvir), dtype=M_ph.dtype)
        for output, dest, signs in (
                ('IDLA', M_ph, (1, -1, -1, 1)),
                ('IL', occupied, (1, -1)), ('DA', virtual, (-1, 1))):
            group = (t for t in terms if t[1].endswith('->' + output))
            accumulate_ee_terms(
                context, group, dest, signs=signs, matrix=True)
        for ki in range(nkpts):
            block = M_ph[ki, ki]
            occ_view = np.einsum('IDLD->ILD', block)
            vir_view = np.einsum('IDIA->IDA', block)
            occ_view += occupied[ki, :, :, None]
            vir_view += virtual[ki]
        return M_ph
    ka_by_ki, _, _ = self._momentum_maps(kshift)
    # Fix the external particle-hole momenta before summing internal lines.
    for ki, kl in product(range(self.nkpts), repeat=2):
        momenta = dict(I=ki, D=ka_by_ki[ki], L=kl, A=ka_by_ki[kl])
        for term in terms:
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


def ee_singles_one_body_corrections(adc, t2, ovov):
    """Build the second-order occupied and virtual one-body corrections.

    Contract first-order doubles with direct and exchange integrals and
    add the Hermitian adjoint. The occupied correction is indexed by the
    external hole momentum and the virtual correction by the external
    particle momentum. At each transfer, their contributions enter the
    singles matrix along the virtual and occupied diagonals, respectively.
    The arrays can be reused for every momentum transfer of this reference.
    """
    kconserv = adc.khelper.kconserv
    k = np.arange(adc.nkpts)

    def ee_one_body(ki):
        kb = kconserv[ki].T
        ints = (ovov[ki].swapaxes(0, 1)
                - 0.5 * ovov[ki, kb, k[:, None]].swapaxes(3, 5))
        occ = -np.einsum('xyIiab,xyLaib->IL', t2[ki], ints)
        ints = ovov[:, ki]
        ints = ints - 0.5 * ints.swapaxes(0, 1).swapaxes(2, 4)
        vir = -np.einsum('xyijDa,xyiAja->DA', t2[:, :, ki], ints)
        return occ + occ.conj().T, vir + vir.conj().T

    rows = adc._parallel_backend.map_kpoints(
        adc, ee_one_body, 4 * t2.nbytes // adc.nkpts)
    return tuple(map(np.asarray, zip(*rows)))


# EE matrix action and term evaluation


def ee_coupling_workspace_bytes(adc):
    """Budget gathered integrals, conjugates, exchanges and index arrays."""
    o, v, n = adc.nocc, adc.nvir, adc.nkpts
    item = np.dtype(adc.t2[0].dtype).itemsize
    return n**3 * (item * (3*o*v*(o**2 + v**2) + 10*o**2*v**2) + 12*8)


def ee_coupling_batch_size(adc):
    """Bound simultaneous triple gathers by the available workspace."""
    count = adc.nkpts**3
    available = min(256e6, (adc.max_memory - lib.current_memory()[0]) * 5e5)
    bytes_per_triple = ee_coupling_workspace_bytes(adc) // count
    capacity = int(available // bytes_per_triple)
    return min(count, capacity, adc.momentum_chunk_size or count)


def prepare_batched_ee_coupling(context, maps, chunk):
    """Gather conserving triples in doubles order, reusing small batches."""
    ka_by_ki, ki_by_ka, kconserv_r2 = maps
    nkpts = len(ka_by_ki)
    contract = context.einsum
    packed = None

    def add(s1, s2, r1, r2):
        """Scatter both coupling directions and cache a full mesh batch."""
        nonlocal packed
        r2 = r2.reshape((-1, *r2.shape[3:]))
        s2 = s2.reshape(r2.shape)
        for start in range(0, nkpts**3, chunk):
            stop = min(start + chunk, nkpts**3)
            batch = packed
            if batch is None:
                ki, kj, kc = np.unravel_index(
                    np.arange(start, stop), (nkpts,) * 3)
                kd = kconserv_r2[ki, kc, kj]
                pair = (kj * nkpts + ki) * nkpts + kd
                holes = (kj * nkpts + ki) * nkpts + kc
                particles = (ki * nkpts + kj) * nkpts + kd
                ovvv = context.gather('ovvv', (ki, kc, ka_by_ki[kj]))
                ovoo = context.gather('ovoo', (ki, kc, kj))
                batch = (kj, ki_by_ka[kd], pair, holes, particles,
                         ovvv, ovoo, ovvv.conj(), ovoo.conj())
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


def prepare_streamed_ee_coupling(eris, context, maps):
    """Stream orbital blocks when a single batch exceeds the budget."""
    ka_by_ki, ki_by_ka, kconserv_r2 = maps
    nkpts = len(ka_by_ki)

    def add(s1, s2, r1, r2):
        """Update both response blocks one integral block at a time."""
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


# Contractions from the EE term tables


class EEContractions(MomentumContractions):
    """Extend the ground tensors with neutral 1h1p and 2h2p responses.

    Holes carry positive momentum signs and particles negative signs.
    Both response blocks have the same external momentum transfer.
    """

    signatures = {
        **MomentumContractions.signatures,
        'r1': (1, -1),
        'r2': (1, 1, -1, -1),
    }


@lru_cache(maxsize=1024)
def _plan_ee_term_momenta(equation, names, shift):
    """Eliminate unit coefficients, branching only on free mesh indices.

    Args:
        equation (str): Orbital contraction with explicit output labels.
        names (tuple): Operand names used to assign momentum signs.
        shift (int): External transfer index.

    Returns:
        tuple: Free labels, substitutions for dependent labels and
        residual conservation checks, in evaluation order.
    """
    inputs, output = equation.split('->')
    constraints = EEContractions.momentum_constraints(
        equation, names, shift)
    unknown = set(inputs.replace(',', '')) - set(output)
    # The third-order singles matrix has two independent particle-hole
    # pairs. Its two-index terms are diagonal in the spectator momentum.
    free = list('IL' if output == 'IDLA' else output[:-1])
    steps = []
    checks = list(constraints)
    while unknown:
        for coeff, rhs in checks:
            missing = unknown.intersection(coeff)
            if len(missing) != 1:
                continue
            label, = missing
            if abs(coeff[label]) == 1:
                terms = [(k, c) for k, c in coeff.items() if k != label]
                steps.append((label, coeff[label], rhs, terms))
                checks.remove((coeff, rhs))
                break
        else:
            label = max(sorted(unknown),
                        key=lambda x: sum(x in c for c, _ in checks))
            free.append(label)
        unknown.remove(label)
    return free, steps, checks


def _iter_ee_term_momentum_batches(context, equation, names, chunk, matrix,
                                   first=None):
    """Evaluate a symbolic plan on bounded slices of the free-index grid.

    Args:
        context: Mesh addition and inverse tables for one transfer.
        equation (str): Orbital contraction in einsum notation.
        names (tuple): Operand keys in contraction order.
        chunk (int): Maximum number of candidate assignments per batch.
        matrix (bool): Select singles matrix axes instead of response axes.
        first (int): Optional fixed first output momentum.

    Yields:
        tuple: Output row indices and a mapping from orbital labels to
        momentum arrays. Different internal sums can target the same row.
    """
    free, steps, checks = _plan_ee_term_momenta(
        equation, names, context.kshift)
    output = equation.split('->')[1]
    ka_by_ki, _, kconserv_r2 = context.adc._momentum_maps(context.kshift)
    nkpts = context.nkpts
    for grid in iter_kpoint_batches(nkpts, len(free), chunk, first):
        mesh = dict(zip(free, grid))
        if matrix:
            # IL and DA use the same external momentum on both sides.
            if output == 'IDLA':
                mesh['D'], mesh['A'] = ka_by_ki[grid[0]], ka_by_ki[grid[1]]
            else:
                index = ka_by_ki[grid[0]] if output == 'DA' else grid[0]
                mesh[output[0]] = mesh[output[1]] = index
        elif len(output) == 2:
            mesh[output[-1]] = ka_by_ki[grid[0]]
        else:
            mesh[output[-1]] = kconserv_r2[grid[0], grid[2], grid[1]]
        for label, sign, rhs, terms in steps:
            total = context.sum_momenta((mesh[x], c) for x, c in terms)
            value = context.add[rhs, context.neg[total]]
            mesh[label] = value if sign > 0 else context.neg[value]
        valid = np.ones(len(grid[0]), dtype=bool)
        for coeff, rhs in checks:
            total = context.sum_momenta((mesh[x], c) for x, c in coeff.items())
            valid &= total == rhs
        if valid.any():
            axes = len(output) - 1
            if matrix:
                axes = 2 if output == 'IDLA' else 1
            rows = tuple(x[valid] for x in grid[:axes])
            momenta = {
                label: np.broadcast_to(values, valid.shape)[valid]
                for label, values in mesh.items()
            }
            yield rows, momenta


def _ee_pair_contraction(context, term):
    """Plan one doubles contraction as a matrix product per pair momentum.

    For IiCa,JDai->IJCD the matrix indices are (I,C), (i,a), (J,D).
    With p = ki - ka fixed, kJ - kD = p and kI - kC = kshift - p.
    Each pair therefore contributes only one independent k index.
    """
    coefficient, equation, names = term
    inputs, output = equation.split('->')
    trial, integral = inputs.split(',')
    left = ''.join(i for i in trial if i in output)
    inner = ''.join(i for i in trial if i in integral)
    right = ''.join(i for i in output if i in integral)
    signs = context.signatures['r2']
    phase = dict(zip(trial, signs))
    phase.update(zip(output, signs))
    _, conjugate = context.conjugation_flags(equation, names, signs)
    eri = getattr(context.eris, names[1])
    n = context.nkpts
    k = np.arange(n)
    add, neg = context.add, context.neg

    # Cache only the n x n partner maps, never the n**4 mesh.
    partners = {}
    totals = (add[context.kshift, neg], k, k)
    for pair, total in zip((left, inner, right), totals):
        first, second = pair
        other = add[total[:, None], neg if phase[first] > 0 else k]
        partners[second] = other if phase[second] > 0 else neg[other]

    def indices(labels, rows, cols, p):
        momenta = {rows[0]: k[:, None], rows[1]: partners[rows[1]][p, :, None],
                   cols[0]: k, cols[1]: partners[cols[1]][p]}
        return tuple(momenta[i] for i in labels[:3])

    def pack(tensor, labels, rows, cols, p):
        blocks = tensor[indices(labels, rows, cols, p)]
        i, j, a, b = (2 + labels.index(x) for x in rows + cols)
        size = n * blocks.shape[i] * blocks.shape[j]
        return np.ascontiguousarray(
            blocks.transpose(0, i, j, 1, a, b)).reshape(size, -1)

    axes = left + right
    dims = dict(zip(output, context.adc.doubles_shape[3:]))
    i, j, c, d = (dims[x] for x in axes)
    order = (1, 2, 4, 5)
    perm = tuple(order[axes.index(x)] for x in output)

    def apply(r2, s2, p):
        a = pack(r2, trial, left, inner, p)
        b = pack(eri, integral, inner, right, p)
        if conjugate:
            np.conjugate(b, out=b)
        result = a @ b
        result *= coefficient
        blocks = result.reshape(n, i, j, n, c, d)
        s2[indices(output, left, right, p)] += blocks.transpose(0, 3, *perm)

    return apply


def prepare_ee_doubles(context):
    """Bind the shared ADC(2)-x and ADC(3) doubles action to one sector."""
    adc = context.adc
    terms = EE_SIGMA_2X['s2']
    backend = adc._parallel_backend
    n = adc.nkpts
    # Allow for two packed matrices, gathers, product and output buffer.
    workspace = 6 * 16 * n**2 * max(adc.nocc, adc.nvir)**4
    dense = all(isinstance(getattr(context.eris, names[1]), np.ndarray)
                for _, _, names in terms)
    plans = []
    if dense and context.einsum is einsum and adc.momentum_chunk_size is None:
        plans = [_ee_pair_contraction(context, term) for term in terms]

    def add(s2, r2):
        # Davidson's growing subspace can reduce free RAM between calls.
        if not plans or workspace > backend._available_bytes(adc):
            context.data['r2'] = r2
            accumulate_ee_terms(context, terms, s2, signs=(1, 1, -1, -1))
            return

        # Within each term different p values write disjoint output blocks.
        # Finish the term before changing the partition of the output.
        with backend.kpoint_mapper(adc, 'ee_doubles', workspace) as run:
            for apply in plans:
                run(partial(apply, r2, s2))

    return add


def accumulate_ee_terms(context, terms, target, *, signs=(1, -1),
                        matrix=False):
    """Contract momentum batches and scatter their contributions in place.

    The leading einsum label Z keeps momentum assignments independent.
    Repeated rows arise when several internal momenta give the same
    external indices. Using add.at preserves every contribution.

    Args:
        context: Tensor sources, backend and mesh arithmetic.
        terms: Coefficient, equation and operand-name triples.
        target (ndarray): Accumulator for matrix or response terms.
        signs (tuple): Momentum signs in output-label order.
        matrix (bool): Select the singles matrix momentum layout.
    """
    adc = context.adc
    terms = tuple(terms)
    available = min(64e6, (adc.max_memory - lib.current_memory()[0]) * 1e5)
    # Only partition dense batches. Lazy readers and their caches are mutable.
    if (terms and adc.nkpts > 1 and context.einsum is einsum
            and adc._parallel_backend._cpu_limit(adc, adc.nkpts) > 1
            and _prepare_ee_threads(context, terms, available)):
        # Each thread owns all internal sums for one output momentum.
        def ee_terms(ki):
            _accumulate_ee_batches(context, terms, target, signs, matrix,
                                   available, ki)
        adc._parallel_backend.map_kpoints(adc, ee_terms, 2 * available)
    else:
        _accumulate_ee_batches(context, terms, target, signs, matrix,
                               available)


def _prepare_ee_threads(context, terms, available):
    """Load shared amplitudes once, before any thread reads the tensors."""
    # The scalar fallback enumerates the full mesh, so every term must
    # fit at least one momentum assignment in the batched path.
    if any(_ee_batch_cost(context, names) > available
           for _, _, names in terms):
        return False
    names = {name for _, _, operands in terms for name in operands}
    pending = {}
    for name in names:
        if name in context.data:
            array = context.data[name]
            if array is not None and not isinstance(array, np.ndarray):
                pending[name] = array
        elif not isinstance(getattr(context.eris, name, None), np.ndarray):
            return False
    if pending:
        free = context.adc._parallel_backend._available_bytes(context.adc)
        if sum(a.nbytes for a in pending.values()) > free * 0.1:
            return False
        for name, array in pending.items():
            context.data[name] = np.asarray(array)
    return True


def _ee_batch_cost(context, names):
    """Estimate one assignment including conjugates and intermediates."""
    rank = max(len(context.signatures[name]) for name in names)
    size = max(context.adc.nocc, context.adc.nvir)**rank
    return 512 + 16 * (2 * len(names) + 4) * size


def _accumulate_ee_batches(context, terms, target, signs, matrix, available,
                           first=None):
    adc = context.adc
    # NumPy releases the GIL for these batched contractions. Calling the
    # optional tensor backend from each thread can serialize the batches.
    contract = (context.einsum if first is None else
                partial(np.einsum, optimize=True))
    for term in terms:
        coefficient, equation, names = term
        if any(context.data.get(name, True) is None for name in names):
            continue
        chunk = int(available // _ee_batch_cost(context, names))
        if chunk < 1 and not matrix:
            # Fix one external momentum assignment at a time.
            ka_by_ki, _, kconserv_r2 = adc._momentum_maps(context.kshift)
            output = equation.split('->')[1]
            for indices in np.ndindex((context.nkpts,) * (len(output) - 1)):
                if len(indices) == 1:
                    last = ka_by_ki[indices[0]]
                else:
                    ki, kj, kc = indices
                    last = kconserv_r2[ki, kc, kj]
                fixed = dict(zip(output, (*indices, last)))
                value = context.contract(term, fixed, signs)
                if value is not None:
                    target[indices] += value
            continue
        chunk = max(1, min(chunk, adc.momentum_chunk_size or chunk))
        conjugate = context.conjugation_flags(equation, names, signs)
        inputs, output = equation.split('->')
        batched = 'Z' + inputs.replace(',', ',Z') + '->Z' + output
        batches = _iter_ee_term_momentum_batches(
            context, equation, names, chunk, matrix, first)
        for rows, momenta in batches:
            operands = []
            for name, labels, conj in zip(names, inputs.split(','), conjugate):
                axes = 3 if len(labels) == 4 else 1
                indices = tuple(momenta[x] for x in labels[:axes])
                value = context.gather(name, indices)
                operands.append(value.conj() if conj else value)
            values = contract(batched, *operands)
            np.add.at(target, rows, coefficient * values)


# Normalization and spectroscopic properties


# EE contraction tables by perturbation order


# IDLA terms act on a hole-particle pair. The caller lifts IL terms with a
# virtual identity and DA terms with an occupied identity.
EE_SINGLES_3 = {
    'ss': (
        (2.0, 'Ia,LADa->IDLA', ('t1_2', 'ovvv')),
        (-1.0, 'Ia,LaDA->IDLA', ('t1_2', 'ovvv')),
        (2.0, 'La,IDAa->IDLA', ('t1_2', 'ovvv')),
        (-1.0, 'La,IaAD->IDLA', ('t1_2', 'ovvv')),
        (-1.0, 'ia,iADa->DA', ('t1_2', 'ovvv')),
        (-1.0, 'ia,iDAa->DA', ('t1_2', 'ovvv')),
        (2.0, 'ia,iaAD->DA', ('t1_2', 'ovvv')),
        (2.0, 'ia,iaDA->DA', ('t1_2', 'ovvv')),
        (-2.0, 'AaDb,Iiac,Libc->IDLA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'AaDb,Iiac,Licb->IDLA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'AaDb,Iica,Libc->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'AaDb,Iica,Licb->IDLA', ('vvvv', 't2_1', 't2_1')),
        (4.0, 'AbaD,Iibc,Liac->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'AbaD,Iibc,Lica->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'AbaD,Iicb,Liac->IDLA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'AbaD,Iicb,Lica->IDLA', ('vvvv', 't2_1', 't2_1')),
        (4.0, 'Abac,IiDb,Liac->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'Abac,IiDb,Lica->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'Abac,iIDb,Liac->IDLA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'Abac,iIDb,Lica->IDLA', ('vvvv', 't2_1', 't2_1')),
        (4.0, 'Dbac,LiAb,Iiac->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'Dbac,LiAb,Iica->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'Dbac,iLAb,Iiac->IDLA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'Dbac,iLAb,Iica->IDLA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'acbd,Iiac,Libd->IL', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'acbd,Iiac,Lidb->IL', ('vvvv', 't2_1', 't2_1')),
        (4.0, 'AaDb,ijac,ijbc->DA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'AaDb,ijac,jibc->DA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'AbaD,ijbc,ijac->DA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'AbaD,ijbc,jiac->DA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'Abac,ijDb,ijac->DA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'Abac,ijDb,jiac->DA', ('vvvv', 't2_1', 't2_1')),
        (-2.0, 'Dbac,ijAb,ijac->DA', ('vvvv', 't2_1', 't2_1')),
        (1.0, 'Dbac,ijAb,jiac->DA', ('vvvv', 't2_1', 't2_1')),
        (4.0, 'IiDa,LAia->IDLA', ('t2_2', 'ovov')),
        (-2.0, 'IiDa,iALa->IDLA', ('t2_2', 'ovov')),
        (4.0, 'LiAa,IDia->IDLA', ('t2_2', 'ovov')),
        (-2.0, 'LiAa,iDIa->IDLA', ('t2_2', 'ovov')),
        (1.0, 'iA,iDIL->IDLA', ('t1_2', 'ovoo')),
        (-2.0, 'iA,IDiL->IDLA', ('t1_2', 'ovoo')),
        (1.0, 'iD,iALI->IDLA', ('t1_2', 'ovoo')),
        (-2.0, 'iD,LAiI->IDLA', ('t1_2', 'ovoo')),
        (-2.0, 'iIDa,LAia->IDLA', ('t2_2', 'ovov')),
        (1.0, 'iIDa,iALa->IDLA', ('t2_2', 'ovov')),
        (-2.0, 'iLAa,IDia->IDLA', ('t2_2', 'ovov')),
        (1.0, 'iLAa,iDIa->IDLA', ('t2_2', 'ovov')),
        (2.0, 'A,IiDa,LiAa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'A,IiDa,iLAa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'A,iIDa,LiAa->IDLA', ('ev', 't2_1', 't2_2')),
        (0.5, 'A,iIDa,iLAa->IDLA', ('ev', 't2_1', 't2_2')),
        (2.0, 'D,LiAa,IiDa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'D,LiAa,iIDa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'D,iLAa,IiDa->IDLA', ('ev', 't2_1', 't2_2')),
        (0.5, 'D,iLAa,iIDa->IDLA', ('ev', 't2_1', 't2_2')),
        (-2.0, 'I,LiAa,IiDa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'I,LiAa,iIDa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'I,iLAa,IiDa->IDLA', ('eo', 't2_1', 't2_2')),
        (-0.5, 'I,iLAa,iIDa->IDLA', ('eo', 't2_1', 't2_2')),
        (-2.0, 'L,IiDa,LiAa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'L,IiDa,iLAa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'L,iIDa,LiAa->IDLA', ('eo', 't2_1', 't2_2')),
        (-0.5, 'L,iIDa,iLAa->IDLA', ('eo', 't2_1', 't2_2')),
        (-2.0, 'IDia,LiAa->IDLA', ('ovov', 't2_2')),
        (-1.5, 'a,LiAa,iIDa->IDLA', ('ev', 't2_1', 't2_2')),
        (0.5, 'a,iIDa,iLAa->IDLA', ('ev', 't2_1', 't2_2')),
        (0.5, 'a,iLAa,iIDa->IDLA', ('ev', 't2_1', 't2_2')),
        (1.0, 'IDia,iLAa->IDLA', ('ovov', 't2_2')),
        (-2.0, 'LAia,IiDa->IDLA', ('ovov', 't2_2')),
        (1.5, 'i,LiAa,iIDa->IDLA', ('eo', 't2_1', 't2_2')),
        (0.5, 'LAia,iIDa->IDLA', ('ovov', 't2_2')),
        (1.0, 'iDIa,LiAa->IDLA', ('ovov', 't2_2')),
        (-0.5, 'i,iIDa,iLAa->IDLA', ('eo', 't2_1', 't2_2')),
        (-0.5, 'iDIa,iLAa->IDLA', ('ovov', 't2_2')),
        (1.0, 'iALa,IiDa->IDLA', ('ovov', 't2_2')),
        (-0.5, 'i,iLAa,iIDa->IDLA', ('eo', 't2_1', 't2_2')),
        (-0.5, 'iALa,iIDa->IDLA', ('ovov', 't2_2')),
        (-2.0, 'Iiab,Laib->IL', ('t2_2', 'ovov')),
        (1.0, 'Iiab,Lbia->IL', ('t2_2', 'ovov')),
        (-2.0, 'Liab,Iaib->IL', ('t2_2', 'ovov')),
        (1.0, 'Liab,Ibia->IL', ('t2_2', 'ovov')),
        (-2.0, 'ia,iaIL->IL', ('t1_2', 'ovoo')),
        (-2.0, 'ia,iaLI->IL', ('t1_2', 'ovoo')),
        (1.0, 'ia,LaiI->IL', ('t1_2', 'ovoo')),
        (1.0, 'ia,IaiL->IL', ('t1_2', 'ovoo')),
        (-2.0, 'ijAa,iDja->DA', ('t2_2', 'ovov')),
        (1.0, 'ijAa,jDia->DA', ('t2_2', 'ovov')),
        (-2.0, 'ijDa,iAja->DA', ('t2_2', 'ovov')),
        (1.0, 'ijDa,jAia->DA', ('t2_2', 'ovov')),
        (-2.0, 'IDaL,ijab,ijAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'IDaL,ijab,jiAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (4.0, 'IDai,ijab,LjAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-2.0, 'IDai,ijab,jLAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-2.0, 'IDai,ijba,LjAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'IDai,ijba,jLAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'ILAa,ijab,ijDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-0.5, 'ILAa,ijab,jiDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-2.0, 'ILij,ikAa,jkDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (1.0, 'ILij,ikAa,kjDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (1.0, 'ILij,kiAa,jkDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'ILij,kiAa,kjDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (2.0, 'Iabi,ijDb,LjAa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'Iabi,ijDb,jLAa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'Iabi,jiDb,LjAa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Iabi,jiDb,jLAa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'IiAD,ijab,Ljab->IDLA', ('oovv', 't2_1', 't2_1')),
        (-0.5, 'IiAD,ijab,Ljba->IDLA', ('oovv', 't2_1', 't2_1')),
        (-4.0, 'IiAa,Ljab,ijDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'IiAa,Ljab,jiDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'IiAa,Ljba,ijDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'IiAa,Ljba,jiDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-4.0, 'Iiab,ijDa,LjAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Iiab,ijDa,jLAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Iiab,jiDa,LjAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'Iiab,jiDa,jLAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (4.0, 'IijL,jkAa,ikDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'IijL,jkAa,kiDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'IijL,kjAa,ikDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (1.0, 'IijL,kjAa,kiDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (4.0, 'Iijk,LjAa,ikDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'Iijk,LjAa,kiDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'Iijk,jLAa,ikDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (1.0, 'Iijk,jLAa,kiDa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'LADi,ijab,Ijab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'LADi,ijab,Ijba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-2.0, 'LAaI,ijab,ijDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'LAaI,ijab,jiDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (4.0, 'LAai,ijab,IjDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-2.0, 'LAai,ijab,jIDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-2.0, 'LAai,ijba,IjDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'LAai,ijba,jIDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'LIDa,ijab,ijAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-0.5, 'LIDa,ijab,jiAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Labi,ijAb,IjDa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'Labi,ijAb,jIDa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'Labi,jiAb,IjDa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Labi,jiAb,jIDa->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'LiDa,Ijab,ijAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'LiDa,Ijab,jiAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'LiDa,Ijba,ijAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'LiDa,Ijba,jiAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-4.0, 'Liab,ijAa,IjDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Liab,ijAa,jIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Liab,jiAa,IjDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'Liab,jiAa,jIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (4.0, 'Lijk,IjDa,ikAa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'Lijk,IjDa,kiAa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'Lijk,jIDa,ikAa->IDLA', ('oooo', 't2_1', 't2_1')),
        (1.0, 'Lijk,jIDa,kiAa->IDLA', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'iADI,ijab,Ljab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (1.0, 'iADI,ijab,Ljba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iADj,Ljab,Iiab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iADj,Ljab,Iiba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iAaI,ijDb,Ljab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iAaI,ijDb,Ljba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iAaI,jiDb,Ljab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iAaI,jiDb,Ljba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iAaj,Ljab,IiDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iAaj,Ljab,iIDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iAaj,Ljba,IiDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iAaj,Ljba,iIDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iDaL,ijAb,Ijab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iDaL,ijAb,Ijba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iDaL,jiAb,Ijab->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iDaL,jiAb,Ijba->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iDaj,Ijab,LiAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iDaj,Ijab,iLAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iDaj,Ijba,LiAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iDaj,Ijba,iLAb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-2.0, 'iIDa,ijab,LjAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (1.0, 'iIDa,ijab,jLAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (1.0, 'iIDa,ijba,LjAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-0.5, 'iIDa,ijba,jLAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (1.0, 'iLAD,ijab,Ijab->IDLA', ('oovv', 't2_1', 't2_1')),
        (-0.5, 'iLAD,ijab,Ijba->IDLA', ('oovv', 't2_1', 't2_1')),
        (-2.0, 'iLAa,ijab,IjDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (1.0, 'iLAa,ijab,jIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (1.0, 'iLAa,ijba,IjDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-0.5, 'iLAa,ijba,jIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (8.0, 'iabj,LiAa,IjDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iabj,LiAa,jIDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iabj,iLAa,IjDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iabj,iLAa,jIDb->IDLA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'ijAD,Liab,Ijab->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijAD,Liab,Ijba->IDLA', ('oovv', 't2_1', 't2_1')),
        (-4.0, 'ijAa,Liab,IjDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijAa,Liab,jIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijAa,Liba,IjDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijAa,Liba,jIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-4.0, 'ijDa,Iiab,LjAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijDa,Iiab,jLAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijDa,Iiba,LjAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijDa,Iiba,jLAb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-4.0, 'ijab,LjAa,IiDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijab,LjAa,iIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijab,jLAa,IiDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijab,jLAa,iIDb->IDLA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'A,ijAa,ijDa->DA', ('ev', 't2_1', 't2_2')),
        (0.5, 'A,ijAa,jiDa->DA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'A,ijDa,ijAa->DA', ('ev', 't2_1', 't2_2')),
        (0.5, 'A,ijDa,jiAa->DA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'D,ijAa,ijDa->DA', ('ev', 't2_1', 't2_2')),
        (0.5, 'D,ijAa,jiDa->DA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'D,ijDa,ijAa->DA', ('ev', 't2_1', 't2_2')),
        (0.5, 'D,ijDa,jiAa->DA', ('ev', 't2_1', 't2_2')),
        (1.0, 'I,Iiab,Liab->IL', ('eo', 't2_1', 't2_2')),
        (-0.5, 'I,Iiab,Liba->IL', ('eo', 't2_1', 't2_2')),
        (1.0, 'I,Liab,Iiab->IL', ('eo', 't2_1', 't2_2')),
        (-0.5, 'I,Liab,Iiba->IL', ('eo', 't2_1', 't2_2')),
        (1.0, 'L,Iiab,Liab->IL', ('eo', 't2_1', 't2_2')),
        (-0.5, 'L,Iiab,Liba->IL', ('eo', 't2_1', 't2_2')),
        (1.0, 'L,Liab,Iiab->IL', ('eo', 't2_1', 't2_2')),
        (-0.5, 'L,Liab,Iiba->IL', ('eo', 't2_1', 't2_2')),
        (-2.0, 'a,Iiab,Liab->IL', ('ev', 't2_1', 't2_2')),
        (1.0, 'a,Iiab,Liba->IL', ('ev', 't2_1', 't2_2')),
        (1.0, 'a,Iiba,Liab->IL', ('ev', 't2_1', 't2_2')),
        (-2.0, 'a,Iiba,Liba->IL', ('ev', 't2_1', 't2_2')),
        (-2.0, 'a,Liab,Iiab->IL', ('ev', 't2_1', 't2_2')),
        (1.0, 'a,Liab,Iiba->IL', ('ev', 't2_1', 't2_2')),
        (1.0, 'a,Liba,Iiab->IL', ('ev', 't2_1', 't2_2')),
        (-2.0, 'a,Liba,Iiba->IL', ('ev', 't2_1', 't2_2')),
        (-2.0, 'a,ijAa,ijDa->DA', ('ev', 't2_1', 't2_2')),
        (1.0, 'a,ijAa,jiDa->DA', ('ev', 't2_1', 't2_2')),
        (-2.0, 'a,ijDa,ijAa->DA', ('ev', 't2_1', 't2_2')),
        (1.0, 'a,ijDa,jiAa->DA', ('ev', 't2_1', 't2_2')),
        (2.0, 'i,Iiab,Liab->IL', ('eo', 't2_1', 't2_2')),
        (-1.0, 'i,Iiab,Liba->IL', ('eo', 't2_1', 't2_2')),
        (2.0, 'i,Liab,Iiab->IL', ('eo', 't2_1', 't2_2')),
        (-1.0, 'i,Liab,Iiba->IL', ('eo', 't2_1', 't2_2')),
        (2.0, 'i,ijAa,ijDa->DA', ('eo', 't2_1', 't2_2')),
        (-1.0, 'i,ijAa,jiDa->DA', ('eo', 't2_1', 't2_2')),
        (2.0, 'i,ijDa,ijAa->DA', ('eo', 't2_1', 't2_2')),
        (-1.0, 'i,ijDa,jiAa->DA', ('eo', 't2_1', 't2_2')),
        (-1.0, 'i,jiAa,ijDa->DA', ('eo', 't2_1', 't2_2')),
        (2.0, 'i,jiAa,jiDa->DA', ('eo', 't2_1', 't2_2')),
        (-1.0, 'i,jiDa,ijAa->DA', ('eo', 't2_1', 't2_2')),
        (2.0, 'i,jiDa,jiAa->DA', ('eo', 't2_1', 't2_2')),
        (-4.0, 'ILab,ijac,ijbc->IL', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ILab,ijac,jibc->IL', ('oovv', 't2_1', 't2_1')),
        (4.0, 'ILij,ikab,jkab->IL', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'ILij,ikab,jkba->IL', ('oooo', 't2_1', 't2_1')),
        (2.0, 'IabL,ijbc,ijac->IL', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'IabL,ijbc,jiac->IL', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'Iabi,ijbc,Ljac->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Iabi,ijbc,Ljca->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Iabi,jibc,Ljac->IL', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'Iabi,jibc,Ljca->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Iiab,ijac,Ljbc->IL', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'Iiab,ijac,Ljcb->IL', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'Iiab,jiac,Ljbc->IL', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Iiab,jiac,Ljcb->IL', ('oovv', 't2_1', 't2_1')),
        (-2.0, 'IijL,jkab,ikab->IL', ('oooo', 't2_1', 't2_1')),
        (1.0, 'IijL,jkab,ikba->IL', ('oooo', 't2_1', 't2_1')),
        (-2.0, 'Iijk,Ljab,ikab->IL', ('oooo', 't2_1', 't2_1')),
        (1.0, 'Iijk,Ljab,ikba->IL', ('oooo', 't2_1', 't2_1')),
        (-4.0, 'Labi,ijbc,Ijac->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Labi,ijbc,Ijca->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Labi,jibc,Ijac->IL', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'Labi,jibc,Ijca->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'Liab,ijac,Ijbc->IL', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'Liab,ijac,Ijcb->IL', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'Liab,jiac,Ijbc->IL', ('oovv', 't2_1', 't2_1')),
        (2.0, 'Liab,jiac,Ijcb->IL', ('oovv', 't2_1', 't2_1')),
        (-2.0, 'Lijk,Ijab,ikab->IL', ('oooo', 't2_1', 't2_1')),
        (1.0, 'Lijk,Ijab,ikba->IL', ('oooo', 't2_1', 't2_1')),
        (-1.0, 'iabj,Iiac,Ljbc->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iabj,Iiac,Ljcb->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iabj,Iica,Ljbc->IL', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iabj,Iica,Ljcb->IL', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'ijab,Iibc,Ljac->IL', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijab,Iibc,Ljca->IL', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijab,Iicb,Ljac->IL', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijab,Iicb,Ljca->IL', ('oovv', 't2_1', 't2_1')),
        (2.0, 'iADj,jkab,ikab->DA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iADj,jkab,ikba->DA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iAaj,jkab,ikDb->DA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iAaj,jkab,kiDb->DA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iAaj,jkba,ikDb->DA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iAaj,jkba,kiDb->DA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iDaj,jkab,ikAb->DA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iDaj,jkab,kiAb->DA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iDaj,jkba,ikAb->DA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iDaj,jkba,kiAb->DA', ('ovvo', 't2_1', 't2_1')),
        (-1.0, 'iabj,ikAa,jkDb->DA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iabj,ikAa,kjDb->DA', ('ovvo', 't2_1', 't2_1')),
        (2.0, 'iabj,kiAa,jkDb->DA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'iabj,kiAa,kjDb->DA', ('ovvo', 't2_1', 't2_1')),
        (-4.0, 'ijAD,ikab,jkab->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijAD,ikab,jkba->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijAa,ikab,jkDb->DA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijAa,ikab,kjDb->DA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijAa,ikba,jkDb->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijAa,ikba,kjDb->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijDa,ikab,jkAb->DA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijDa,ikab,kjAb->DA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijDa,ikba,jkAb->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijDa,ikba,kjAb->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijab,jkAa,ikDb->DA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijab,jkAa,kiDb->DA', ('oovv', 't2_1', 't2_1')),
        (-1.0, 'ijab,kjAa,ikDb->DA', ('oovv', 't2_1', 't2_1')),
        (2.0, 'ijab,kjAa,kiDb->DA', ('oovv', 't2_1', 't2_1')),
        (-2.0, 'ijkl,ikAa,jlDa->DA', ('oooo', 't2_1', 't2_1')),
        (1.0, 'ijkl,ikAa,ljDa->DA', ('oooo', 't2_1', 't2_1')),
        (-0.5, 'A,LiAa,iIDa->IDLA', ('ev', 't2_1', 't2_2')),
        (0.5, 'L,LiAa,iIDa->IDLA', ('eo', 't2_1', 't2_2')),
        (2.0, 'a,IiDa,LiAa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'a,IiDa,iLAa->IDLA', ('ev', 't2_1', 't2_2')),
        (2.0, 'a,LiAa,IiDa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'a,iIDa,LiAa->IDLA', ('ev', 't2_1', 't2_2')),
        (-1.0, 'a,iLAa,IiDa->IDLA', ('ev', 't2_1', 't2_2')),
        (-2.0, 'i,IiDa,LiAa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'i,IiDa,iLAa->IDLA', ('eo', 't2_1', 't2_2')),
        (-2.0, 'i,LiAa,IiDa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'i,iIDa,LiAa->IDLA', ('eo', 't2_1', 't2_2')),
        (1.0, 'i,iLAa,IiDa->IDLA', ('eo', 't2_1', 't2_2')),
    ),
}

EE_SIGMA_2X = {
    's2': (
        (1.0, 'ijab,abCD->ijCD', ('r2', 'vvvv')),
        (2.0, 'IiCa,JDai->IJCD', ('r2', 'ovvo')),
        (-1.0, 'IiCa,iJDa->IJCD', ('r2', 'oovv')),
        (-1.0, 'IiaC,JDai->IJCD', ('r2', 'ovvo')),
        (-1.0, 'IiaD,iJCa->IJCD', ('r2', 'oovv')),
        (2.0, 'JiDa,ICai->IJCD', ('r2', 'ovvo')),
        (-1.0, 'JiDa,iICa->IJCD', ('r2', 'oovv')),
        (-1.0, 'JiaC,iIDa->IJCD', ('r2', 'oovv')),
        (-1.0, 'JiaD,ICai->IJCD', ('r2', 'ovvo')),
        (1.0, 'ijCD,IiJj->IJCD', ('r2', 'oooo')),
    ),
}

# The keys select the output sector. The r1 or r2 operand selects the
# input sector for each coupling.
EE_SIGMA_3 = {
    's1': (
        (2.0, 'IiDa,a,ia->ID', ('r2', 'ev', 't1_2')),
        (-2.0, 'IiDa,i,ia->ID', ('r2', 'eo', 't1_2')),
        (-1.0, 'IiaD,a,ia->ID', ('r2', 'ev', 't1_2')),
        (1.0, 'IiaD,i,ia->ID', ('r2', 'eo', 't1_2')),
        (-4.0, 'IiDa,jkab,kbji->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'IiDa,jkab,jbki->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'IiaD,jkab,kbji->ID', ('r2', 't2_1', 'ovoo')),
        (-1.0, 'IiaD,jkab,jbki->ID', ('r2', 't2_1', 'ovoo')),
        (-1.0, 'Iiab,jkab,kDji->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'Iiab,jkab,jDki->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'ijDa,ikab,kbIj->ID', ('r2', 't2_1', 'ovoo')),
        (-1.0, 'ijDa,ikab,Ibkj->ID', ('r2', 't2_1', 'ovoo')),
        (-1.0, 'ijDa,ikba,kbIj->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'ijDa,ikba,Ibkj->ID', ('r2', 't2_1', 'ovoo')),
        (-4.0, 'ijDa,jkab,kbIi->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'ijDa,jkab,Ibki->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'ijDa,jkba,kbIi->ID', ('r2', 't2_1', 'ovoo')),
        (-1.0, 'ijDa,jkba,Ibki->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'ijab,ikab,kDIj->ID', ('r2', 't2_1', 'ovoo')),
        (-4.0, 'ijab,ikab,IDkj->ID', ('r2', 't2_1', 'ovoo')),
        (-1.0, 'ijab,ikba,kDIj->ID', ('r2', 't2_1', 'ovoo')),
        (2.0, 'ijab,ikba,IDkj->ID', ('r2', 't2_1', 'ovoo')),
        (-2.0, 'IiDa,ijbc,jbac->ID', ('r2', 't2_1', 'ovvv')),
        (4.0, 'IiDa,ijbc,jcab->ID', ('r2', 't2_1', 'ovvv')),
        (1.0, 'IiaD,ijbc,jbac->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'IiaD,ijbc,jcab->ID', ('r2', 't2_1', 'ovvv')),
        (1.0, 'Iiab,ijac,jDbc->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'Iiab,ijac,jcbD->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'Iiab,ijbc,jDac->ID', ('r2', 't2_1', 'ovvv')),
        (4.0, 'Iiab,ijbc,jcaD->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'Iiab,ijca,jDbc->ID', ('r2', 't2_1', 'ovvv')),
        (1.0, 'Iiab,ijca,jcbD->ID', ('r2', 't2_1', 'ovvv')),
        (1.0, 'Iiab,ijcb,jDac->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'Iiab,ijcb,jcaD->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'ijDa,ijbc,Ibac->ID', ('r2', 't2_1', 'ovvv')),
        (1.0, 'ijDa,ijbc,Icab->ID', ('r2', 't2_1', 'ovvv')),
        (4.0, 'ijab,ijac,IDbc->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'ijab,ijac,IcbD->ID', ('r2', 't2_1', 'ovvv')),
        (-2.0, 'ijab,ijbc,IDac->ID', ('r2', 't2_1', 'ovvv')),
        (1.0, 'ijab,ijbc,IcaD->ID', ('r2', 't2_1', 'ovvv')),
        (2.0, 'ILab,ecDa,ecdb,Ld->ID', ('oovv', 't2_1', 't2_1', 'r1')),
        (-1.0, 'ILab,ecDa,cedb,Ld->ID', ('oovv', 't2_1', 't2_1', 'r1')),
        (-1.0, 'IabL,ecDb,ecda,Ld->ID', ('ovvo', 't2_1', 't2_1', 'r1')),
        (2.0, 'IabL,ecDb,ceda,Ld->ID', ('ovvo', 't2_1', 't2_1', 'r1')),
    ),
    's2': (
        (1.0, 'Ia,ijCD,iajJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'Ja,ijCD,jaiI->IJCD', ('r1', 't2_1', 'ovoo')),
        (-2.0, 'iC,JjDa,jaiI->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'iC,JjDa,iajI->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'iC,jIDa,iajJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'iC,jJDa,jaiI->IJCD', ('r1', 't2_1', 'ovoo')),
        (-2.0, 'iD,IjCa,jaiJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'iD,IjCa,iajJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'iD,jICa,jaiJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'iD,jJCa,iajI->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'ia,IjCD,jaiJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (-2.0, 'ia,IjCD,iajJ->IJCD', ('r1', 't2_1', 'ovoo')),
        (1.0, 'ia,jJCD,jaiI->IJCD', ('r1', 't2_1', 'ovoo')),
        (-2.0, 'ia,jJCD,iajI->IJCD', ('r1', 't2_1', 'ovoo')),
        (-1.0, 'Ia,JiDb,iaCb->IJCD', ('r1', 't2_1', 'ovvv')),
        (2.0, 'Ia,JiDb,ibCa->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'Ia,iJCb,iaDb->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'Ia,iJDb,ibCa->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'Ja,IiCb,iaDb->IJCD', ('r1', 't2_1', 'ovvv')),
        (2.0, 'Ja,IiCb,ibDa->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'Ja,iICb,ibDa->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'Ja,iIDb,iaCb->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'iC,IJab,iaDb->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'iD,IJab,ibCa->IJCD', ('r1', 't2_1', 'ovvv')),
        (2.0, 'ia,IJCb,iaDb->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'ia,IJCb,ibDa->IJCD', ('r1', 't2_1', 'ovvv')),
        (2.0, 'ia,JIDb,iaCb->IJCD', ('r1', 't2_1', 'ovvv')),
        (-1.0, 'ia,JIDb,ibCa->IJCD', ('r1', 't2_1', 'ovvv')),
    ),
}

EE_TRANSITION_2 = {
    ('occ', 'vir'): (
        (1.0, 'IC->IC', ('r1',)),
        (-1.0, 'Ia,ijab,ijCb->IC', ('r1', 't2_1', 't2_1')),
        (0.5, 'Ia,ijab,jiCb->IC', ('r1', 't2_1', 't2_1')),
        (-1.0, 'iC,ijab,Ijab->IC', ('r1', 't2_1', 't2_1')),
        (0.5, 'iC,ijab,Ijba->IC', ('r1', 't2_1', 't2_1')),
        (2.0, 'ia,ijab,IjCb->IC', ('r1', 't2_1', 't2_1')),
        (-1.0, 'ia,ijab,jICb->IC', ('r1', 't2_1', 't2_1')),
        (-1.0, 'ia,ijba,IjCb->IC', ('r1', 't2_1', 't2_1')),
        (0.5, 'ia,ijba,jICb->IC', ('r1', 't2_1', 't2_1')),
    ),
    ('vir', 'occ'): (
        (2.0, 'ia,LiAa->AL', ('r1', 't2_1')),
        (-1.0, 'ia,iLAa->AL', ('r1', 't2_1')),
        (2.0, 'ia,LiAa->AL', ('r1', 't2_2')),
        (-1.0, 'ia,iLAa->AL', ('r1', 't2_2')),
    ),
    ('occ', 'occ'): (
        (-1.0, 'Ia,La->IL', ('r1', 't1_2')),
        (-2.0, 'Iiab,Liab->IL', ('r2', 't2_1')),
        (1.0, 'Iiab,Liba->IL', ('r2', 't2_1')),
    ),
    ('vir', 'vir'): (
        (1.0, 'iC,iA->AC', ('r1', 't1_2')),
        (2.0, 'ijCa,ijAa->AC', ('r2', 't2_1')),
        (-1.0, 'ijCa,jiAa->AC', ('r2', 't2_1')),
    ),
}

EE_TRANSITION_2X = {
    ('occ', 'occ'): (
        (-2.0, 'Iiab,Jiab->IJ', ('r2', 't2_2')),
        (1.0, 'Iiab,Jiba->IJ', ('r2', 't2_2')),
    ),
    ('vir', 'vir'): (
        (2.0, 'ijBa,ijAa->AB', ('r2', 't2_2')),
        (-1.0, 'ijBa,jiAa->AB', ('r2', 't2_2')),
    ),
}

EE_TRANSITION_3 = {
    ('occ', 'occ'): (
        (-1.0, 'Ia,La->IL', ('r1', 't1_3')),
        (-1.0, 'Ia,Liab,ib->IL', ('r1', 't2_1', 't1_2')),
        (0.5, 'Ia,Liba,ib->IL', ('r1', 't2_1', 't1_2')),
        (1.0, 'ia,Liab,Ib->IL', ('r1', 't2_1', 't1_2')),
        (-2.0, 'ia,Liba,Ib->IL', ('r1', 't2_1', 't1_2')),
    ),
    ('vir', 'vir'): (
        (1.0, 'iC,iA->AC', ('r1', 't1_3')),
        (1.0, 'iC,ijAa,ja->AC', ('r1', 't2_1', 't1_2')),
        (-0.5, 'iC,jiAa,ja->AC', ('r1', 't2_1', 't1_2')),
        (-1.0, 'ia,ijAa,jC->AC', ('r1', 't2_1', 't1_2')),
        (2.0, 'ia,jiAa,jC->AC', ('r1', 't2_1', 't1_2')),
    ),
    ('occ', 'vir'): (
        (-1.0, 'Ia,ijCb,ijab->IC', ('r1', 't2_1', 't2_2')),
        (0.5, 'Ia,ijCb,jiab->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'Ia,ijab,ijCb->IC', ('r1', 't2_1', 't2_2')),
        (0.5, 'Ia,ijab,jiCb->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'iC,Ijab,ijab->IC', ('r1', 't2_1', 't2_2')),
        (0.5, 'iC,Ijab,ijba->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'iC,ijab,Ijab->IC', ('r1', 't2_1', 't2_2')),
        (0.5, 'iC,ijab,Ijba->IC', ('r1', 't2_1', 't2_2')),
        (2.0, 'ia,IjCb,ijab->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'ia,IjCb,ijba->IC', ('r1', 't2_1', 't2_2')),
        (2.0, 'ia,ijab,IjCb->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'ia,ijab,jICb->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'ia,ijba,IjCb->IC', ('r1', 't2_1', 't2_2')),
        (0.5, 'ia,ijba,jICb->IC', ('r1', 't2_1', 't2_2')),
        (-1.0, 'ia,jICb,ijab->IC', ('r1', 't2_1', 't2_2')),
        (0.5, 'ia,jICb,ijba->IC', ('r1', 't2_1', 't2_2')),
    ),
    ('vir', 'occ'): (
        (-0.6666666666666666, 'ia,LiAb,jkac,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,LiAb,jkac,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-2.6666666666666665, 'ia,Liba,jkAc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,Liba,jkAc,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,Libc,jkAa,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,ijab,LkAc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,ijab,LkAc,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,ijab,kLAc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,ijab,kLAc,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,ijba,LkAc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,ijba,LkAc,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,ijba,kLAc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,ijbc,LkAa,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,ijbc,LkAa,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-2.6666666666666665, 'ia,jiAa,Lkbc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,jiAa,Lkbc,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,jiAb,Lkca,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,Liab,jkAc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,Liab,jkAc,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,Libc,jkAa,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,iLAb,jkac,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.16666666666666666, 'ia,iLAb,jkac,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,ijAa,Lkbc,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,ijAa,Lkbc,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-2.6666666666666665, 'ia,ijAb,Lkac,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,ijAb,Lkac,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,ijAb,Lkca,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,ijAb,Lkca,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.16666666666666666, 'ia,ijba,kLAc,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.16666666666666666, 'ia,ijbc,kLAa,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (0.3333333333333333, 'ia,ijbc,kLAa,jkcb->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (1.3333333333333333, 'ia,jiAb,Lkac,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,jiAb,Lkac,kjbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
        (-0.6666666666666666, 'ia,jiAb,Lkca,jkbc->AL',
         ('r1', 't2_1', 't2_1', 't2_1')),
    ),
}


# Ground-state singles through third order for full transition moments.
# Each term gives its coefficient, contraction and ordered operand names.
SINGLES_AMPLITUDES_3 = (
    (2.0, 'd,ilad,ld->ia', ('ev', 't2_1', 't1_2')),
    (-1.0, 'd,liad,ld->ia', ('ev', 't2_1', 't1_2')),
    (-2.0, 'l,ilad,ld->ia', ('eo', 't2_1', 't1_2')),
    (1.0, 'l,liad,ld->ia', ('eo', 't2_1', 't1_2')),
    (1.0, 'a,ilad,ld->ia', ('ev', 't2_1', 't1_2')),
    (-0.5, 'a,liad,ld->ia', ('ev', 't2_1', 't1_2')),
    (-1.0, 'i,ilad,ld->ia', ('eo', 't2_1', 't1_2')),
    (0.5, 'i,liad,ld->ia', ('eo', 't2_1', 't1_2')),
    (2.0, 'ld,iadl->ia', ('t1_2', 'ovvo')),
    (-1.0, 'ld,laid->ia', ('t1_2', 'ovov')),
    (2.0, 'ld,ldai->ia', ('t1_2', 'ovvo')),
    (-1.0, 'ld,liad->ia', ('t1_2', 'oovv')),
    (-1.5, 'lmad,mdli->ia', ('t2_2', 'ovoo')),
    (0.5, 'mlad,mdli->ia', ('t2_2', 'ovoo')),
    (0.5, 'lmad,ldmi->ia', ('t2_2', 'ovoo')),
    (-0.5, 'mlad,ldmi->ia', ('t2_2', 'ovoo')),
    (1.5, 'ilde,lead->ia', ('t2_2', 'ovvv')),
    (-0.5, 'lide,lead->ia', ('t2_2', 'ovvv')),
    (-0.5, 'ilde,ldae->ia', ('t2_2', 'ovvv')),
    (0.5, 'lide,ldae->ia', ('t2_2', 'ovvv')),
    (-2.0, 'ildf,mefa,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'ildf,mefa,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (2.0, 'lidf,mefa,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'lidf,mefa,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'ildf,mafe,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-2.0, 'ildf,mafe,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'lidf,mafe,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'lidf,mafe,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'ilfd,mefa,mled->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'ilfd,mafe,mled->ia', ('t2_1', 'ovvv', 't2_1')),
    (2.0, 'ilaf,mefd,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'ilaf,mefd,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.5, 'liaf,mefd,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.5, 'liaf,mefd,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'ilaf,mdfe,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'ilaf,mdfe,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.5, 'liaf,mdfe,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-0.5, 'liaf,mdfe,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (2.0, 'lmdf,iaef,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'lmdf,iaef,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'mldf,iaef,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'mldf,iaef,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-0.5, 'lmdf,ifea,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.5, 'lmdf,ifea,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.5, 'mldf,ifea,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-0.5, 'mldf,ifea,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'mlfd,iaef,mled->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'mlfd,ifea,mled->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.25, 'lmef,iedf,lmad->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.25, 'lmef,iedf,mlad->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.25, 'mlef,iedf,lmad->ia', ('t2_1', 'ovvv', 't2_1')),
    (-0.25, 'mlef,iedf,mlad->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.25, 'lmef,ifde,lmad->ia', ('t2_1', 'ovvv', 't2_1')),
    (-0.25, 'lmef,ifde,mlad->ia', ('t2_1', 'ovvv', 't2_1')),
    (-0.25, 'mlef,ifde,lmad->ia', ('t2_1', 'ovvv', 't2_1')),
    (0.25, 'mlef,ifde,mlad->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'ilaf,mefd,mled->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.0, 'ilfd,mefa,lmde->ia', ('t2_1', 'ovvv', 't2_1')),
    (-1.0, 'ilfd,mefa,mlde->ia', ('t2_1', 'ovvv', 't2_1')),
    (1.25, 'inde,lamn,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.25, 'inde,lamn,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.25, 'nide,lamn,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (0.25, 'nide,lamn,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.25, 'inde,maln,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (0.25, 'inde,maln,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (0.25, 'nide,maln,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.25, 'nide,maln,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'inad,lemn,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.5, 'inad,lemn,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.5, 'niad,lemn,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'niad,lemn,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.5, 'inad,meln,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'inad,meln,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'niad,meln,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.5, 'niad,meln,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.5, 'inad,lemn,lmed->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.5, 'inad,meln,mled->ia', ('t2_1', 'ovoo', 't2_1')),
    (-2.0, 'lnde,ianm,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'lnde,ianm,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'nlde,ianm,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.0, 'nlde,ianm,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (0.5, 'lnde,naim,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.5, 'lnde,naim,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-0.5, 'nlde,naim,lmde->ia', ('t2_1', 'ovoo', 't2_1')),
    (0.5, 'nlde,naim,mlde->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.0, 'nled,ianm,mled->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'nled,naim,mled->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.0, 'lnde,ienm,lmad->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'lnde,ienm,mlad->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'nlde,ienm,lmad->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.0, 'nlde,ienm,mlad->ia', ('t2_1', 'ovoo', 't2_1')),
    (2.0, 'lnde,neim,lmad->ia', ('t2_1', 'ovoo', 't2_1')),
    (-3.0, 'lnde,neim,mlad->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.0, 'nlde,neim,lmad->ia', ('t2_1', 'ovoo', 't2_1')),
    (2.0, 'nlde,neim,mlad->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'nled,ienm,mlad->ia', ('t2_1', 'ovoo', 't2_1')),
    (-1.0, 'nled,neim,mlad->ia', ('t2_1', 'ovoo', 't2_1')),
    (1.0, 'lned,ienm,lmad->ia', ('t2_1', 'ovoo', 't2_1')),
)
