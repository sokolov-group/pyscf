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

"""Memory-bounded restricted EA matrix-vector contractions.

The shared charged driver initializes sigma and applies the pole sign
and finite-size correction. These kernels accumulate into sigma1 and
sigma2 in place. Only reference operands may be conjugated. Trial
vectors r1 and r2 are read-only, including for complex momenta.
"""

import numpy as np

from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_momentum import einsum


def apply_adc2_terms(adc, eris, kshift, r1, r2, sigma1, sigma2):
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


def apply_doubles_interaction(adc, eris, kshift, r2, sigma2):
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
                    sigma2[ki, kx] += contract_virtual_ladder(
                        adc, r2[ki, kw], eris.Lvv, kx, ky, kw)
                else:
                    sigma2[ki, kx] += contract_virtual_ladder(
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


def apply_third_order_coupling(adc, eris, kshift, r1, r2, sigma1, sigma2):
    """Dress the singles-doubles couplings with first-order doubles."""
    _apply_ovoo(adc, eris, kshift, r1, r2, sigma1, sigma2)
    _ovvv_to_singles_kw(adc, eris, kshift, r2, sigma1)
    _ovvv_to_singles_kz(adc, eris, kshift, r2, sigma1)
    _ovvv_to_doubles(adc, eris, kshift, r1, sigma2)


def _apply_ovoo(adc, eris, kshift, r1, r2, sigma1, sigma2):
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


def _ovvv_to_singles_kw(adc, eris, kshift, r2, sigma1):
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


def _ovvv_to_singles_kz(adc, eris, kshift, r2, sigma1):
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


def _ovvv_to_doubles(adc, eris, kshift, r1, sigma2):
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


def contract_virtual_ladder(adc, r2, vvvv, ka, kb, kc):
    r"""Contract one EA doubles block with a virtual-particle ladder.

    For the selected momenta, evaluate
    :math:`s_i^{ab}=\sum_{cd} V_{ab,cd}^* r_i^{cd}`, where V is the
    stored particle-particle integral block. Reconstruct virtual
    slices from DF factors when those are supplied instead.

    Args:
        adc: EA driver supplying orbital and mesh dimensions.
        r2 (ndarray): Doubles block of shape (nocc, nvir, nvir).
        vvvv: Five-dimensional Lvv DF factors or an indexable normalized
            stored tensor with three leading k axes and four virtual axes.
        ka, kb, kc (int): Particle momenta; kd = kconserv[ka, kc, kb].
            Reconstruction is limited by this driver's chunk_size.

    Returns:
        ndarray: Contiguous ladder contribution of shape
        (nocc, nvir, nvir). DF reconstruction includes division by nkpts;
        stored integral blocks already contain this normalization.

    Examples:
        For density-fitted integrals at Gamma, use
        ``contract_virtual_ladder(adc, r2, eris.Lvv, 0, 0, 0)``.
    """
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
