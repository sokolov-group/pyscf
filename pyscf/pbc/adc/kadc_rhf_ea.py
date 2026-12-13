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

"""Periodic restricted ADC for electron attachment."""

import numpy as np

from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc import tools
from pyscf.pbc.adc import kadc_rdm, kadc_rhf, kadc_rhf_ea_stream
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_momentum import build_sigma_contraction, einsum
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import padding_k_idx


def get_imds(adc, eris=None, kshift=0):
    """Build the EA singles block M_ab for all k points.

    Prepare reference amplitudes first. Pass active MO integrals in
    eris to reuse them across the Hamiltonian and Davidson steps.
    The result has shape (nkpts, nvir, nvir) and retains the
    orbital-energy sign. kshift selects a block only in matvec and
    get_diag, so all requested momenta share this intermediate.

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcea = KRADCEA(kmf).run(0)
        >>> with mykradcea.ao2mo() as eris:
        ...     intermediate = mykradcea.get_imds(eris)
        >>> intermediate.shape
        (2, 1, 1)
    """
    if eris is None:
        eris = adc.ao2mo()
    M_ab = adc._get_adc0_ham()
    adc._get_adc2_ham(eris, M_ab)
    if adc.method == 'adc(3)':
        adc._get_adc3_ham(eris, M_ab)
    return M_ab


def _get_adc0_ham(adc):
    """Return diagonal virtual orbital energies for all k points."""
    blocks = np.zeros((adc.nkpts, adc.n_singles, adc.n_singles),
                      dtype=adc.padded_coeff.dtype)
    indices = np.arange(adc.n_singles)
    blocks[:, indices, indices] = adc.e_vir
    return blocks


# Matrix rows have the phase of an outgoing configuration. Conjugate
# contractions written in the opposite (incoming) orbital order.
def _get_adc2_ham(adc, eris, M=None):
    r"""Add the second-order EA singles correction.

    This helper contributes to the 1p-1p singles block of the ADC effective
    Hamiltonian M; see doi:10.1063/1.5131771. The EA convention uses the
    accumulated M_ab intermediate directly.

    Args:
        eris (_ChemistsERIs): Open active-space integrals in chemist
            notation.
        M (ndarray, optional): Accumulation target, shape (nkpts, nvir,
            nvir). None allocates a zero correction.

    Returns:
        ndarray: The correction alone, or the updated input M. The physical
        singles block is this intermediate. Requires first-order t2.
        ADC(2)-x uses the same singles correction as ADC(2).
    """
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    eris_ovov = eris.ovov
    if M is None:
        M = np.zeros((adc.nkpts, adc.nvir, adc.nvir),
                     dtype=adc.padded_coeff.dtype)
    M_ab = M
    # Accumulate the doubles contribution at fixed external particle
    # momentum.
    for ka in range(nkpts):
        kb = ka
        for kl in range(nkpts):
            for km in range(nkpts):

                kd = kconserv[kl, ka, km]
                t2_1_mla = adc.t2[0][km, kl, ka]
                M_ab[ka] += 0.5 * 0.5 * einsum(
                    'mlad,lbmd->ab',
                    t2_1_mla, eris_ovov[kl, kb, km]).conj()
                M_ab[ka] -= 0.5 * 0.5 * einsum(
                    'mlad,ldmb->ab',
                    t2_1_mla, eris_ovov[kl, kd, km]).conj()

                t2_1_lma = adc.t2[0][kl, km, ka]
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

                t2_1_lmb = adc.t2[0][kl, km, kb]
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

                t2_1_mlb = adc.t2[0][km, kl, kb]
                M_ab[ka] += 0.5 * 0.5 * einsum(
                    'mlbd,lamd->ab',
                    t2_1_mlb.conj(), eris_ovov[kl, ka, km].conj()).conj()
                M_ab[ka] -= 0.5 * 0.5 * einsum(
                    'mlbd,ldma->ab',
                    t2_1_mlb.conj(), eris_ovov[kl, kd, km].conj()).conj()
                del t2_1_mlb
    return M_ab


def _get_adc3_ham(adc, eris, M=None):
    r"""Add only the third-order EA singles correction.

    This helper contributes to the 1p-1p singles block of the ADC effective
    Hamiltonian M; see doi:10.1063/1.5131771. The EA convention uses the
    accumulated M_ab intermediate directly.

    Args:
        eris (_ChemistsERIs): Open integrals including the required
            occupied/virtual blocks or their density-fitting factors.
        M (ndarray, optional): Accumulation target, shape (nkpts, nvir,
            nvir). None allocates a zero correction.

    Returns:
        ndarray: The correction alone, or M updated in place. Requires
        ADC(3) reference amplitudes and intermediates. Lower orders are
        supplied separately by _get_adc0_ham() and _get_adc2_ham(). The
        physical singles block is this intermediate.
    """
    if M is None:
        M = np.zeros((adc.nkpts, adc.nvir, adc.nvir),
                     dtype=adc.padded_coeff.dtype)
    M_ab = M
    start = logger.process_clock(), logger.perf_counter()
    _add_second_order_singles(adc, M_ab, eris)
    logger.timer_debug1(adc, 'ADC(3) particle singles and ovvv', *start)
    for ka in range(adc.nkpts):
        _add_second_order_doubles(adc, M_ab[ka], eris, ka)
        _add_mixed_pairs(adc, M_ab[ka], eris, ka)
        _add_occupied_density(adc, M_ab[ka], eris, ka)
        _add_virtual_ladder(adc, M_ab[ka], eris, ka)
    return M_ab


def _add_second_order_singles(adc, M_ab, eris):
    """Contract second-order singles with stored or sliced ovvv."""
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    kconserv = adc.khelper.kconserv
    t1_2 = adc.t1[0]
    for ka in range(nkpts):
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


def _add_second_order_doubles(adc, M_ab, eris, ka):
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


def _add_mixed_pairs(adc, M_ab, eris, ka):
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


def _add_occupied_density(adc, M_ab, eris, ka):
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


def _add_virtual_ladder(adc, M_ab, eris, ka):
    """Add the particle ladder and virtual density contractions."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kb = ka
    t2_1 = adc.t2[0]
    for km in range(nkpts):
        for kl in range(nkpts):
            kf = kconserv[km, ka, kl]
            ladder = adc.imds.t2_1_vvvv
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
                _add_virtual_density(
                    adc, M_ab, eris, density, ka, ke)


def _add_virtual_density(adc, target, eris, density, ka, ke):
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


def get_diag(adc, kshift, imds=None, eris=None):
    """Build the Davidson diagonal in 1p and 2p1h order.

    Select M_ab at kshift from get_imds(). The doubles use orbital
    energy differences with kb fixed by momentum conservation.
    Exclude padded configurations from low-energy initial guesses.
    """
    if imds is None:
        imds = adc.get_imds(eris=eris)
    e_occ, e_vir = adc.e_occ, adc.e_vir
    dtype = np.result_type(imds, e_occ, e_vir)
    diagonal = np.empty(adc.vector_size(), dtype=dtype)
    singles = diagonal[:adc.n_singles]
    doubles = diagonal[adc.n_singles:].reshape(adc.doubles_shape)
    singles[:] = np.diagonal(imds[kshift])
    # At fixed ki, kb runs over partners of all ka.
    partners = adc.khelper.kconserv[kshift]
    for ki in range(adc.nkpts):
        kb = partners[:, ki]
        doubles[ki] = (e_vir[:, None, :, None]
                       + e_vir[kb, None, None, :])
        doubles[ki] -= e_occ[ki, None, :, None, None]
    if adc.frozen is not None or any(
            coeff.shape[1] != adc.nmo for coeff in adc.mo_coeff):
        singles[:], doubles[:] = adc._mask_frozen(
            singles, doubles, kshift, const=LARGE_DENOM)
    return diagonal


def _mask_frozen(adc, singles, doubles, kshift, const=0.0):
    """Fill padded 1p and 2p1h entries with const at kshift."""
    occupied, virtual = padding_k_idx(adc)
    active_singles = np.full_like(singles, const)
    active_doubles = np.full_like(doubles, const)
    active_singles[virtual[kshift]] = singles[virtual[kshift]]
    partners = adc.khelper.kconserv[kshift]
    for ki, ka in np.ndindex(adc.nkpts, adc.nkpts):
        kb = partners[ka, ki]
        idx = np.ix_([ki], [ka], occupied[ki],
                     virtual[ka], virtual[kb])
        active_doubles[idx] = doubles[idx]
    return active_singles, active_doubles


def matvec(adc, kshift, imds=None, eris=None):
    """Bind the singles matrix, integrals and finite-size correction.

    Trial vectors pack 1p and 2p1h configurations in C order.
    Select the streaming implementation if the smallest batch exceeds
    the memory budget.

    Args:
        kshift (int): EA orbital momentum.
        imds (ndarray, optional): All singles blocks from get_imds().
        eris: Integral owner kept alive while the action is in use.

    Returns:
        callable: Apply the EA Hamiltonian to a packed trial vector.
    """
    if eris is None:
        eris = adc.ao2mo()
    if imds is None:
        imds = adc.get_imds(eris=eris)
    madelung = None
    if adc.method != 'adc(2)' and adc.exxdiv is not None:
        madelung = tools.madelung(adc.cell, adc.kpts)
    contract = build_sigma_contraction(adc, eris, kshift, imds[kshift])
    log = logger.new_logger(adc)

    def sigma(trial):
        start = logger.process_clock(), logger.perf_counter()
        result, r2, sigma2 = contract(trial)
        if madelung is not None:
            sigma2 -= madelung * r2
        log.timer_debug1('completed sigma vector calculation', *start)
        return result

    return sigma


def _apply_adc2_terms(context, kb, kd, r1, r2, sigma1, sigma2):
    """Couple a particle to two particles and one hole.

    Args:
        context (MomentumContractions): Integrals, energies and mesh maps.
        kb, kd (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nvir.
        r2 (ndarray): Trial doubles (nkpts, nkpts, nocc, nvir, nvir).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Initialize each selected doubles row exactly once.
    """
    contract = context.contract_batch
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


def _apply_doubles_interaction(context, kx, ky, kj, r2, sigma2):
    """Particle ladder and particle-hole terms of the EA doubles action.

    Args:
        context (MomentumContractions): Integrals, energies and mesh maps.
        kx, ky, kj (ndarray): Equal-length vectors of free mesh indices.
        r2 (ndarray): Trial doubles (nkpts, nkpts, nocc, nvir, nvir).
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Sum repeated rows over the internal momentum.
    """
    contract, conserve = context.contract_batch, context.kconserv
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


def _apply_third_order_coupling(context, kx, ky, kh,
                                r1, r2, sigma1, sigma2):
    """Second-order singles-doubles couplings for EA-ADC(3).

    Args:
        context (MomentumContractions): Integrals, energies and mesh maps.
        kx, ky, kh (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nvir.
        r2 (ndarray): Trial doubles (nkpts, nkpts, nocc, nvir, nvir).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Add both directions of the dressed coupling.
    """
    contract, conserve = context.contract_batch, context.kconserv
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


def _metric_overlap(adc, kshift, left, right):
    """Overlap EA vectors with exchange of both particles and momenta."""
    split = adc.n_singles
    overlap = np.vdot(left[:split], right[:split])
    bra = left[split:].reshape(adc.doubles_shape)
    ket = right[split:].reshape(adc.doubles_shape)
    partners = adc.khelper.kconserv[kshift]
    for ki, ka in np.ndindex(bra.shape[:2]):
        kb = partners[ka, ki]
        block = bra[ki, ka]
        exchanged = ket[ki, kb].swapaxes(1, 2)
        overlap += 2 * np.vdot(block, ket[ki, ka])
        overlap -= np.vdot(block, exchanged)
    return overlap


def get_properties(adc, kshift, U, nroots=None, *, energies=None):
    """Project normalized EA roots onto transition orbitals.

    Args:
        kshift (int): Momentum of the attached electron.
        U (ndarray): Root columns (vector_size(), nroots), scaled in place.
        nroots (int, optional): Column count. Defaults to adc.nroots.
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
    if nroots is None:
        nroots = adc.nroots
    if U.shape != (adc.vector_size(), nroots):
        raise ValueError('U must have shape (vector_size(), nroots).')
    T = adc.get_trans_moments(kshift)
    adc.renormalize_eigenvectors(kshift, U, nroots)
    X = T @ U
    kadc_rhf.resolve_degenerate_poles(adc, kshift, energies, U, X)
    return 2.0 * einsum('pi,pi->i', X.conj(), X).real, X


def get_trans_moments(adc, kshift):
    r"""Assemble the EA transition matrix for every active MO.

    Each row is the effective creation-operator vector for
    one MO at kshift. It maps normalized ADC eigenvectors to spectroscopic
    amplitudes as :math:`X=T U`; this T does not yet contain a root axis.

    Args:
        kshift (int): Orbital k point.

    Returns:
        ndarray: Complex matrix of shape (nmo, vector_size()). MO rows use
        padded active occupied-then-virtual ordering. Perturbative terms
        follow method and approx_trans_moments.

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcea = KRADCEA(kmf).run(0)
        >>> mykradcea.get_trans_moments(0).shape
        (2, 5)
    """
    nmo = adc.nmo
    # Fill rows directly to avoid duplicating a full transition matrix.
    moments = np.empty((nmo, adc.vector_size()), dtype=complex)
    for orb in range(nmo):
        moments[orb] = adc.get_trans_moments_orbital(orb, kshift)
    return moments


def get_trans_moments_orbital(adc, orb, kshift):
    r"""Build the effective electron-attachment transition vector for one
    MO.

    Ground-state amplitudes dress the leading one-particle transition
    and introduce two-particle/one-hole components. Optional higher-order
    terms follow method and approx_trans_moments.

    Args:
        orb (int): Padded active MO index in [0, nmo), with occupied MOs
            first and virtual MOs beginning at nocc.
        kshift (int): Momentum sector and orbital k point.

    Returns:
        ndarray: Complex vector of length vector_size(). Stacking these
        vectors over orb produces the rows of get_trans_moments().

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcea = KRADCEA(kmf).run(0)
        >>> mykradcea.get_trans_moments_orbital(0, 0).shape
        (5,)
    """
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
        _add_third_order_transition(adc, T1, orb, kshift)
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


def _add_third_order_transition(adc, T1, orb, kshift):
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


class KRADCEA(kadc_rhf.KRADCBase):
    r"""Solve EA-ADC in the 1p and 2p1h basis for a KRHF reference.

    Args:
        mf (KRHF, Cell or KRADCBase): Reference, periodic cell, or another ADC
            object. kernel() prepares reference amplitudes before solving
            roots. ADC conversion preserves common data and clears root
            results.
        frozen (int or sequence, optional): KMP2 frozen-space override.
        mo_coeff, mo_occ, mo_energy (sequence[ndarray], optional): Per-k
            orbital overrides. See KRADCBase.__init__ for inheritance and reset
            rules.
        kpts (array_like, optional): Cartesian inverse-Bohr mesh for a Cell;
            shape (nkpts, 3). None uses Gamma. See KRADCBase for shared
            settings.

    Attributes:
        method (str): 'adc(2)', 'adc(2)-x' or 'adc(3)', defaulting to ADC(2)
            for new references.
        E, P (ndarray): Energies in Hartree and dimensionless spectroscopic
            factors, each shaped (nsectors, nroots), after kernel().
        U (ndarray): Root vectors, shape (nsectors, nroots, vector_size()).
        X (ndarray): Spectroscopic amplitudes, shape (nsectors, nmo, nroots).
        converged (ndarray): Boolean convergence flags matching E.

    Vectors concatenate a one-particle block of length nvir and a C-flattened
    two-particle/one-hole tensor of shape (nkpts, nkpts, nocc, nvir, nvir).
    Results follow kptlist order. Converted objects share an amplitude-storage
    owner; recomputing either object preserves the other object's reference
    arrays.

    The inherited run() method returns this object for chaining. Use run(0) to
    prepare only the reference, or run(nroots) for all sectors. Use kernel(...,
    kptlist=...) when selecting individual momentum sectors.

    Methods:
        renormalize_eigenvectors: Normalize charged eigenvectors in the spin-
            adapted ADC metric.
        get_diag: Construct the electron-attachment Davidson diagonal.
        matvec: Return a callable applying the electron-attachment effective
            Hamiltonian.
        get_trans_moments_orbital: Build the effective electron-attachment
            transition vector for one MO.
        make_rdm1_eigenvectors: Contract left/right charged vectors into an
            active MO density.

    Examples:
        Create the two-k-point helium reference below; lattice vectors
        are in Angstrom and energies are in Hartree:

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcea = KRADCEA(kmf).run(0)
        >>> excitation_results = mykradcea.kernel(nroots=1, kptlist=[0])
        >>> energies = mykradcea.E
        >>> vectors = mykradcea.U
        >>> strengths = mykradcea.P
        >>> amplitudes = mykradcea.X
        >>> energies.round(6).tolist()
        [[1.558245]]
        >>> vectors.shape, amplitudes.shape
        ((1, 1, 5), (1, 2, 1))
    """

    _stream = kadc_rhf_ea_stream
    _strength_label = 'Spec factor'

    make_rdm1_eigenvectors = kadc_rdm.make_rdm1_eigenvectors
    _add_state_density = kadc_rdm.add_ea_density
    make_rdm1 = kadc_rdm.make_rdm1

    n_singles = kadc_rhf.n_singles
    n_doubles = kadc_rhf.n_doubles
    vector_size = kadc_rhf.vector_size
    gen_matvec = kadc_rhf.gen_matvec
    renormalize_eigenvectors = kadc_rhf.renormalize_eigenvectors

    # Davidson guesses, shared intermediates and result storage.
    _project_guess = kadc_rhf._project_guess
    _shared_imds = kadc_rhf._shared_imds
    _worker_extra_bytes = kadc_rhf._worker_extra_bytes
    _transition_shape = kadc_rhf._transition_shape
    _prepare_root_vectors = kadc_rhf._prepare_root_vectors

    @property
    def _needs_vvvv(self):
        """The particle ladder also enters the extended doubles block."""
        return self.method == 'adc(2)-x' or super()._needs_vvvv

    def _worker_blocks(self):
        """Keep the particle coupling and higher-order EA ladder blocks."""
        blocks = {'ovvv', 'Lov', 'Lvv'}
        if self.method != 'adc(2)':
            blocks.update(('ovoo', 'ovvo', 'oovv', 'vvvv'))
        return blocks

    get_imds = get_imds
    _get_adc0_ham = _get_adc0_ham
    _get_adc2_ham = _get_adc2_ham
    _get_adc3_ham = _get_adc3_ham
    get_diag = get_diag
    _mask_frozen = _mask_frozen
    matvec = matvec
    _apply_adc2_terms = staticmethod(_apply_adc2_terms)
    _apply_doubles_interaction = staticmethod(_apply_doubles_interaction)
    _apply_third_order_coupling = staticmethod(_apply_third_order_coupling)
    _metric_overlap = _metric_overlap
    get_properties = get_properties
    get_trans_moments = get_trans_moments
    get_trans_moments_orbital = get_trans_moments_orbital

    @property
    def singles_shape(self):
        r"""Describe the EA singles block before C-order flattening.

        Returns:
            tuple[int]: (nvir,), including active-space padding. The selected
            momentum sector fixes the one-particle momentum.

        Examples:
            Reshape the singles part of a sector vector with
            ``vector[:solver.n_singles].reshape(solver.singles_shape)``.
        """
        return (self.nvir,)

    @property
    def doubles_shape(self):
        r"""Return the EA doubles shape in the matrix-action axis order.

        Returns:
            tuple[int]: nkpts, nkpts, nocc, nvir, nvir,
            including padding; the sector fixes the unstored third momentum.

        Examples:
            Reshape ``vector[solver.n_singles:]`` to ``solver.doubles_shape``
            to recover the momentum and orbital axes.
        """
        return (self.nkpts, self.nkpts, self.nocc, self.nvir, self.nvir)
