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

"""Memory-bounded restricted IP matrix-vector contractions.

The shared charged driver initializes sigma and applies the pole sign
and finite-size correction. These kernels accumulate into sigma1 and
sigma2 in place. Only reference operands may be conjugated. Trial
vectors r1 and r2 are read-only, including for complex momenta.
"""

import numpy as np

from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_tensor import einsum


def apply_base(adc, eris, kshift, r1, r2, sigma1, sigma2):
    """Add ADC(2) couplings and the independent doubles energies."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    e_occ, e_vir = adc.e_occ, adc.e_vir
    # Couple the two-hole/one-particle amplitudes back to singles.
    eris_ovoo = eris.ovoo
    for kj in range(nkpts):
        for kk in range(nkpts):
            ka = kconserv[kk, kshift, kj]
            ki = kconserv[kj, kk, ka]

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


def apply_doubles(adc, eris, kshift, r2, sigma2):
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


def apply_third_order_coupling(adc, eris, kshift, r1, r2, sigma1, sigma2):
    """Dress the singles-doubles couplings with first-order doubles."""
    _ovvv_to_singles(adc, eris, kshift, r2, sigma1)
    _ovvv_to_doubles(adc, eris, kshift, r1, sigma2)
    _ovoo_to_singles(adc, eris, kshift, r2, sigma1)
    _ovoo_to_doubles(adc, eris, kshift, r1, sigma2)


def _ovvv_to_singles(adc, eris, kshift, r2, sigma1):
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


def _ovvv_to_doubles(adc, eris, kshift, r1, sigma2):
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


def _ovoo_to_singles(adc, eris, kshift, r2, sigma1):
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


def _ovoo_to_doubles(adc, eris, kshift, r1, sigma2):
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
