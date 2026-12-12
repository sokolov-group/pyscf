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

"""Second-order periodic doubles for ADC references and transition moments."""
import numpy as np

from pyscf import lib
from pyscf.pbc import tools
from pyscf.pbc.adc.lib import einsum
from pyscf.pbc.cc.kccsd_rhf import _get_epq
from pyscf.pbc.lib import kpts_helper


def second_order_doubles(adc, eris, t2, ladder, out, occ, vir):
    """Use batched EE-ADC(2) sums for small blocks on an unpadded mesh."""
    n, o, v = adc.nkpts, adc.nocc, adc.nvir
    # Includes stored blocks, two gathered operands, maps and intermediates.
    budget = n**3 * (t2.dtype.itemsize * (8*o**2*v**2 + 3*(o**4 + v**4)) + 128)
    if (adc._neutral and adc.method == 'adc(2)' and
            budget < (adc.max_memory - lib.current_memory()[0]) * 1e6 and
            all(len(x) == o for x in occ) and all(len(x) == v for x in vir)
            and hasattr(eris, 'vvvv_kpoint_normalized')):
        _batched(adc, eris, np.asarray(t2), ladder, out)
    else:
        _stream(adc, eris, t2, ladder, out, occ, vir)


def _batched(adc, eris, t2, ladder, out):
    """Fix ki and contract a batch p=(kj,ka) over internal momentum x.

    The independent momenta of a stored amplitude are (ki,kj,ka). A
    particle-particle integral is indexed by (kc,kd,ka). Reconstruct it
    only once across all occupied momenta, including for DF references.
    """
    n = adc.nkpts
    conserve = adc.khelper.kconserv
    oooo, oovv, ovvo = map(np.asarray, (eris.oooo, eris.oovv, eris.ovvo))
    if eris.vvvv is None:
        blocks = eris.vvvv_kpoint_normalized
        vvvv = np.empty(blocks.shape, dtype=blocks.dtype)
        for triple in np.ndindex(blocks.shape[:3]):
            vvvv[triple] = blocks[triple]
    else:
        vvvv = np.asarray(eris.vvvv)

    madelung = (0 if adc.exxdiv is None
                else tools.madelung(adc.cell, adc.kpts))
    kj, ka = np.indices((n, n)).reshape(2, -1, 1)
    kk = np.arange(n)[None, :]
    shape = t2.shape[1:]
    for ki in range(n):
        kb = conserve[ki, ka, kj]
        # kk plays the role of kc in the particle-particle ladder.
        kd = conserve[ki, kk, kj]
        block = np.einsum('pxijcd,pxcdab->pijab', t2[ki, kj, kk],
                          vvvv[kk, kd, ka].conj())
        ladder[ki] = block.reshape(shape)
        if madelung:
            block -= 2 * madelung * t2[ki].reshape(block.shape)

        # Direct and exchange terms share particle momenta.
        kc = conserve[ki, ka, kk]
        block -= np.einsum('pxkjbc,pxkica->pijab', oovv[kk, kj, kb],
                           t2[kk, ki, kc])
        block += np.einsum('pxkcbj,pxkica->pijab', ovvo[kk, kc, kb],
                           2*t2[kk, ki, kc] - t2[ki, kk, kc].swapaxes(2, 3))
        kc = conserve[kk, ka, kj]
        block -= np.einsum('pxkibc,pxjkca->pijab', oovv[kk, ki, kb],
                           t2[kj, kk, kc])
        kc = conserve[ka, kj, kk]
        block -= np.einsum('pxkjac,pxikcb->pijab', oovv[kk, kj, ka],
                           t2[ki, kk, kc])
        kc = conserve[ka, ki, kk]
        block -= np.einsum('pxkiac,pxkjcb->pijab', oovv[kk, ki, ka],
                           t2[kk, kj, kc])
        block += np.einsum('pxkcai,pxkjcb->pijab', ovvo[kk, kc, ka],
                           2*t2[kk, kj, kc] - t2[kj, kk, kc].swapaxes(2, 3))
        kl = conserve[kj, kk, ki]
        block += np.einsum('pxkilj,pxklab->pijab', oooo[kk, ki, kl],
                           t2[kk, kl, ka])

        eia = adc.e_occ[ki, :, None] - adc.e_vir[None, :, None, :]
        ejb = adc.e_occ[:, None, :, None] - adc.e_vir[kb.reshape(n, n)][:, :, None]
        out[ki] = block.reshape(shape) / (eia[:, :, :, None, :, None]
                                         + ejb[:, :, None, :, None, :])


def _stream(adc, eris, t2_1, t2_1_vvvv, t2_2, nonzero_opadding, nonzero_vpadding):
    """Retain block-wise disk access and padding sentinels for large meshes."""
    nkpts, nocc, nvir = adc.nkpts, adc.nocc, adc.nvir
    kconserv = adc.khelper.kconserv
    mo_e_o, mo_e_v = adc.e_occ, adc.e_vir
    eris_oooo = eris.oooo
    eris_ovvo = eris.ovvo
    eris_oovv = eris.oovv

    # Store the particle-particle ladder for reuse in higher orders.
    for ka, kb, kc in kpts_helper.loop_kkk(nkpts):
        kd = kconserv[ka, kc, kb]
        for ki in range(nkpts):
            kj = kconserv[ka, ki, kb]
            if isinstance(eris.vvvv, np.ndarray):
                amplitude = t2_1[ki, kj, kc].reshape(
                    nocc * nocc, nvir * nvir)
                integral = eris.vvvv[kc, kd, ka].reshape(
                    nvir * nvir, nvir * nvir)
                t2_1_vvvv[ki, kj, ka] += (
                    amplitude @ integral.conj()).reshape(
                    nocc, nocc, nvir, nvir)
            elif eris.vvvv is None:
                t2_1_vvvv[ki, kj, ka] += adc._contract_ladder(
                    t2_1[ki, kj, kc], eris.Lvv, ka, kb, kc)
            else:
                t2_1_vvvv[ki, kj, ka] += adc._contract_ladder(
                    t2_1[ki, kj, kc], eris.vvvv, kc, kd, ka)

    if adc.exxdiv is not None:
        madelung = tools.madelung(adc.cell, adc.kpts)
    for ki, kj, ka in kpts_helper.loop_kkk(nkpts):
        amplitude = t2_1_vvvv[ki, kj, ka]
        if adc.exxdiv is not None:
            amplitude -= 2.0 * madelung * t2_1[ki, kj, ka]
        for kk in range(nkpts):

            kc = kconserv[ki, ka, kk]
            kb = kconserv[kj, kk, kc]
            amplitude -= einsum(
                'kjbc,kica->ijab',
                eris_oovv[kk, kj, kb], t2_1[kk, ki, kc])

            kc = kconserv[kk, ka, kj]
            kb = kconserv[ki, kk, kc]
            amplitude -= einsum(
                'kibc,jkca->ijab',
                eris_oovv[kk, ki, kb], t2_1[kj, kk, kc])

            kc = kconserv[ka, kj, kk]
            kb = kconserv[ki, kc, kk]
            amplitude -= einsum(
                'kjac,ikcb->ijab',
                eris_oovv[kk, kj, ka], t2_1[ki, kk, kc])

            kc = kconserv[ka, ki, kk]
            kb = kconserv[kk, kc, kj]
            amplitude -= einsum(
                'kiac,kjcb->ijab',
                eris_oovv[kk, ki, ka], t2_1[kk, kj, kc])

        for kl in range(nkpts):
            kk = kconserv[kj, kl, ki]
            amplitude += einsum(
                'kilj,klab->ijab',
                eris_oooo[kk, ki, kl], t2_1[kk, kl, ka])

        for kk in range(nkpts):

            kc = kconserv[ki, ka, kk]
            kb = kconserv[kc, kk, kj]

            amplitude += 2 * einsum(
                'kcbj,kica->ijab',
                eris_ovvo[kk, kc, kb], t2_1[kk, ki, kc])
            kc = kconserv[kk, ka, ki]
            amplitude -= einsum(
                'kcbj,ikca->ijab',
                eris_ovvo[kk, kc, kb], t2_1[ki, kk, kc])

            kc = kconserv[kk, ki, ka]
            kb = kconserv[kk, kj, kc]
            amplitude += 2 * einsum(
                'kcai,kjcb->ijab',
                eris_ovvo[kk, kc, ka], t2_1[kk, kj, kc])

            kc = kconserv[kk, ki, ka]
            kb = kconserv[kj, kk, kc]
            amplitude -= einsum(
                'kcai,jkcb->ijab',
                eris_ovvo[kk, kc, ka], t2_1[kj, kk, kc])

        kb = kconserv[ki, ka, kj]
        eia = _get_epq(
            [0, nocc, ki, mo_e_o, nonzero_opadding],
            [0, nvir, ka, mo_e_v, nonzero_vpadding],
            fac=[1.0, -1.0])

        ejb = _get_epq(
            [0, nocc, kj, mo_e_o, nonzero_opadding],
            [0, nvir, kb, mo_e_v, nonzero_vpadding],
            fac=[1.0, -1.0])
        eijab = eia[:, None, :, None] + ejb[:, None, :]

        t2_2[ki, kj, ka] = amplitude / eijab
