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

"""Periodic ADC amplitudes, scratch storage and correlation energy."""
import tempfile
import time

import h5py
import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import tools
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.mp.kmp2 import padding_k_idx
from pyscf.pbc.adc.lib import check_implemented, einsum
from pyscf.pbc.cc.kccsd_rhf import _get_epq
from pyscf.pbc.lib import kpts_helper


def second_order_doubles(adc, eris, t2, ladder, out, occ, vir):
    """Build second-order ground-state doubles in the supplied buffers.

    Args:
        adc: Restricted driver defining the mesh and memory limit.
        eris: MO integrals or density-fitting factors.
        t2: First-order doubles with axes (ki, kj, ka, i, j, a, b).
            Momentum conservation fixes kb.
        ladder: Output buffer for the particle-particle ladder.
        out: Output buffer for the second-order doubles amplitudes.
        occ: Active occupied positions in each padded k-point block.
        vir: Active virtual positions in each padded k-point block.

    Notes:
        The batched path requires uniform unpadded orbital spaces and
        normalized virtual integrals. The streaming path also supports
        padded orbitals and disk-backed buffers.
    """
    n, o, v = adc.nkpts, adc.nocc, adc.nvir
    # Includes stored blocks, two gathered operands, maps and intermediates.
    budget = n**3 * (t2.dtype.itemsize * (8*o**2*v**2 + 3*(o**4 + v**4)) + 128)
    if (budget < (adc.max_memory - lib.current_memory()[0]) * 1e6 and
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
        eb = adc.e_vir[kb.reshape(n, n)]
        ejb = adc.e_occ[:, None, :, None] - eb[:, :, None]
        out[ki] = block.reshape(shape) / (eia[:, :, :, None, :, None]
                                          + ejb[:, :, None, :, None, :])


def _stream(adc, eris, t2_1, t2_1_vvvv, t2_2, nonzero_opadding,
            nonzero_vpadding):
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


class _AmplitudeStorage:
    r"""Own the HDF5 scratch arrays shared by converted periodic ADC objects.

    ADC instances keep a reference to this owner rather than closing another
    object's arrays. Storage is released when the last owner reference is
    dropped, including after a source ADC recomputes its amplitudes.

    Methods:
        __init__: Open the temporary amplitude file.
        __del__: Release the file when its last owner exits.
    """

    def __init__(self):
        r"""Open an anonymous scratch file and its HDF5 array container.

        Attributes:
            temporary_file: Binary temporary file removed on close.
            file (h5py.File): Array storage; datasets remain valid while this
                owner is retained by at least one ADC instance.
        """
        self.temporary_file = tempfile.TemporaryFile()
        self.file = h5py.File(self.temporary_file, 'a')

    def __del__(self):
        r"""Close scratch handles after the last ADC releases this owner.

        Returns:
            None: Already-closed or partially initialized handles are ignored
            so cleanup is safe during exception handling and interpreter exit.
        """
        for name in ('file', 'temporary_file'):
            handle = getattr(self, name, None)
            if handle is not None:
                try:
                    handle.close()
                except (AttributeError, OSError, ValueError):
                    pass


def _first_order_doubles(self, eris, t2_1, nonzero_opadding, nonzero_vpadding):
    """Write one occupied momentum at a time on an unpadded mesh."""
    nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
    mo_e_o, mo_e_v = self.e_occ, self.e_vir
    budget = 4 * t2_1.nbytes // nkpts
    if (budget < (self.max_memory - lib.current_memory()[0]) * 1e6
            and all(len(x) == nocc for x in nonzero_opadding)
            and all(len(x) == nvir for x in nonzero_vpadding)):
        for ki in range(nkpts):
            kb = self.khelper.kconserv[ki].T
            eia = mo_e_o[ki, :, None] - mo_e_v[:, None, :]
            ejb = mo_e_o[:, None, :, None] - mo_e_v[kb][:, :, None, :]
            denom = (eia[None, :, :, None, :, None]
                     + ejb[:, :, None, :, None, :])
            block = eris.ovov[ki].conj().transpose(1, 0, 2, 4, 3, 5)
            t2_1[ki] = block / denom
        return

    kconserv = self.khelper.kconserv
    touched = np.zeros((nkpts, nkpts, nkpts), dtype=bool)

    # A momentum triple and its virtual exchange share energy denominators.
    for ki, kj, ka in kpts_helper.loop_kkk(nkpts):
        if touched[ki, kj, ka]:
            continue

        kb = kconserv[ki, ka, kj]
        # Assign large denominators to padded orbital indices.
        eia = _get_epq(
            [0, nocc, ki, mo_e_o, nonzero_opadding],
            [0, nvir, ka, mo_e_v, nonzero_vpadding],
            fac=[1.0, -1.0])

        ejb = _get_epq(
            [0, nocc, kj, mo_e_o, nonzero_opadding],
            [0, nvir, kb, mo_e_v, nonzero_vpadding],
            fac=[1.0, -1.0])
        eijab = eia[:, None, :, None] + ejb[:, None, :]

        t2_1[ki, kj, ka] = eris.ovov[ki, ka, kj].conj().transpose(
            (0, 2, 1, 3)) / eijab

        if ka != kb:
            eijba = eijab.transpose(0, 1, 3, 2)
            t2_1[ki, kj, kb] = eris.ovov[ki, kb, kj].conj().transpose(
                (0, 2, 1, 3)) / eijba

        touched[ki, kj, ka] = touched[ki, kj, kb] = True


def _second_order_singles(adc, eris, t2, singles):
    """Contract direct and exchange terms over a pair of mesh indices."""
    n, o, v = adc.nkpts, adc.nocc, adc.nvir
    size = n**3 * t2.dtype.itemsize * (6*o**2*v**2 + 3*o*v*(o**2 + v**2))
    if (size > (adc.max_memory - lib.current_memory()[0]) * 1e6
            or not hasattr(eris, 'ovvv_kpoint_normalized')):
        _stream_singles(adc, eris, t2, singles)
        return

    t2 = np.asarray(t2)
    ovoo = np.asarray(eris.ovoo)
    if eris.ovvv is None:
        blocks = eris.ovvv_kpoint_normalized
        ovvv = np.empty(blocks.shape, dtype=blocks.dtype)
        for triple in np.ndindex(blocks.shape[:3]):
            ovvv[triple] = blocks[triple]
    else:
        ovvv = np.asarray(eris.ovvv)
    conserve = adc.khelper.kconserv
    kk, kc = np.indices((n, n)).reshape(2, -1)
    for ki in range(n):
        kd = conserve[ki, kc, kk]
        direct = t2[ki, kk, kc]
        exchange = t2[kk, ki, kc].swapaxes(1, 2)
        singles[ki] += np.einsum('pkdac,pikcd->ia', ovvv[kk, kd, ki],
                                 1.5 * direct - 0.5 * exchange)
        singles[ki] += np.einsum('pkcad,pikcd->ia', ovvv[kk, kc, ki],
                                 0.5 * (exchange - direct))

        # For the occupied contraction the free pair is (kk, kl).
        kl = kc
        particle = conserve[kk, ki, kl]
        direct = t2[kk, kl, ki]
        exchange = t2[kl, kk, ki].swapaxes(1, 2)
        singles[ki] -= np.einsum('plcki,pklac->ia', ovoo[kl, particle, kk],
                                 1.5 * direct - 0.5 * exchange)
        singles[ki] += np.einsum('pkcli,pklac->ia', ovoo[kk, particle, kl],
                                 0.5 * (direct - exchange))


def _stream_singles(self, eris, t2_1, t1_2):
    """Stream occupied slices to keep DF and disk reads bounded."""
    nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
    kconserv = self.khelper.kconserv
    eris_ovoo = eris.ovoo
    for ki in range(nkpts):
        for kk in range(nkpts):
            for kc in range(nkpts):
                kd = kconserv[ki, kc, kk]
                ka = kconserv[kc, kk, kd]

                # Reconstruct DF integrals in occupied slices for the
                # singles update.
                if eris.ovvv is None:
                    chunk_size = self.chunk_size
                    chunk_size = min(chunk_size, nocc)
                    a = 0
                    for p in range(0, nocc, chunk_size):
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kk, kd],
                            eris.Lvv[ka, kc],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        k = eris_ovvv.shape[0]
                        t1_2[ki] += 1.5 * einsum(
                            'kdac,ikcd->ia',
                            eris_ovvv, t2_1[ki, kk, kc, :, a:a + k])
                        t1_2[ki] -= 0.5 * einsum(
                            'kdac,kicd->ia',
                            eris_ovvv, t2_1[kk, ki, kc, a:a + k, :])
                        del eris_ovvv
                        eris_ovvv = _ChemistsERIs.ovvv_df(
                            eris.Lov[kk, kc],
                            eris.Lvv[ka, kd],
                            p,
                            chunk_size).reshape(
                            -1, nvir, nvir, nvir) / nkpts
                        t1_2[ki] -= 0.5 * einsum(
                            'kcad,ikcd->ia',
                            eris_ovvv, t2_1[ki, kk, kc, :, a:a + k])
                        t1_2[ki] += 0.5 * einsum(
                            'kcad,kicd->ia',
                            eris_ovvv, t2_1[kk, ki, kc, a:a + k, :])
                        del eris_ovvv
                        a += k
                else:
                    eris_ovvv = eris.ovvv
                    t1_2[ki] += 1.5 * einsum(
                        'kdac,ikcd->ia',
                        eris_ovvv[kk, kd, ka], t2_1[ki, kk, kc])
                    t1_2[ki] -= 0.5 * einsum(
                        'kdac,kicd->ia',
                        eris_ovvv[kk, kd, ka], t2_1[kk, ki, kc])
                    t1_2[ki] -= 0.5 * einsum(
                        'kcad,ikcd->ia',
                        eris_ovvv[kk, kc, ka], t2_1[ki, kk, kc])
                    t1_2[ki] += 0.5 * einsum(
                        'kcad,kicd->ia',
                        eris_ovvv[kk, kc, ka], t2_1[kk, ki, kc])
                    del eris_ovvv

            for kl in range(nkpts):
                kc = kconserv[kk, ki, kl]
                ka = kconserv[kl, kc, kk]

                t1_2[ki] -= 1.5 * einsum(
                    'lcki,klac->ia',
                    eris_ovoo[kl, kc, kk], t2_1[kk, kl, ka])
                t1_2[ki] += 0.5 * einsum(
                    'lcki,lkac->ia',
                    eris_ovoo[kl, kc, kk], t2_1[kl, kk, ka])
                t1_2[ki] -= 0.5 * einsum(
                    'kcli,lkac->ia',
                    eris_ovoo[kk, kc, kl], t2_1[kl, kk, ka])
                t1_2[ki] += 0.5 * einsum(
                    'kcli,klac->ia',
                    eris_ovoo[kk, kc, kl], t2_1[kk, kl, ka])


def amplitudes(self, eris=None):
    r"""Populate self.t1, self.t2 and the ladder intermediate.

    First-order doubles use :math:`t_{ij}^{ab,(1)} =
    (ia|jb)^*/(\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b)`.
    Three independent k axes fix the fourth by momentum conservation.
    ADC(3) adds second-order doubles. Ground-state singles through the
    orders needed for the requested transition-moment approximation
    are retained in t1; omitted orders are None.

    Args:
        eris (_ChemistsERIs, optional): Active-space integral container.

    Returns:
        None: Results remain on the driver. Doubles are backed by the
        scratch file owned by this instance.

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
        >>> mykradcbase = KRADCBase(kmf)
        >>> with mykradcbase.ao2mo() as eris:
        ...     mykradcbase.amplitudes(eris)
        ...     print(mykradcbase.t2[0].shape)
        (2, 2, 2, 1, 1, 1, 1)
    """
    if eris is None:
        eris = self.ao2mo()

    cput0 = (time.process_time(), time.time())
    log = logger.Logger(self.stdout, self.verbose)

    self.method = check_implemented(self.method)

    nmo = self.nmo
    nocc = self.nocc
    nvir = nmo - nocc
    nkpts = self.nkpts

    # Release the scratch storage from the previous kernel call.
    self._close_amp_scratch()

    # Save first-order doubles in momentum-resolved disk storage.
    self._amp_storage = _AmplitudeStorage()
    tf, f = self._amp_storage.temporary_file, self._amp_storage.file
    # Keep scratch storage alive for solvers sharing these amplitudes.
    self._amp_h5file = f
    self._amp_tmpfile = tf
    t2_1 = f.create_dataset(
        't2_1',
        (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir),
        dtype=eris.ovov.dtype)

    mo_e_o, mo_e_v = self.e_occ, self.e_vir

    # Locate occupied and virtual elements that are not padding.
    nonzero_opadding, nonzero_vpadding = padding_k_idx(self, kind='split')

    _first_order_doubles(self, eris, t2_1, nonzero_opadding, nonzero_vpadding)

    cput0 = log.timer_debug1(
        'Completed t2_1 amplitude calculation', *cput0)

    t1_2 = None
    if self.approx_trans_moments is False or self.method == "adc(3)":
        # Build second-order singles from the first-order doubles.
        t1_2 = np.zeros((nkpts, nocc, nvir), dtype=t2_1.dtype)
        _second_order_singles(self, eris, t2_1, t1_2)
        for ki in range(nkpts):
            ka = ki
            eia = _get_epq(
                [0, nocc, ki, mo_e_o, nonzero_opadding],
                [0, nvir, ka, mo_e_v, nonzero_vpadding],
                fac=[1.0, -1.0])
            t1_2[ki] = t1_2[ki] / eia

        cput0 = log.timer_debug1(
            'Completed t1_2 amplitude calculation', *cput0)

    t2_2 = None
    t1_3 = None
    t2_1_vvvv = None

    if self._needs_t2_2:
        # Build second-order doubles and retain the virtual ladder.
        t2_1_vvvv = f.create_dataset(
            't2_1_vvvv',
            (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir),
            dtype=eris.ovov.dtype)
        t2_2 = f.create_dataset(
            't2_2',
            (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir),
            dtype=eris.ovov.dtype)
        second_order_doubles(
            self, eris, t2_1, t2_1_vvvv, t2_2,
            nonzero_opadding, nonzero_vpadding)

        cput0 = log.timer_debug1(
            'Completed t2_2 amplitude calculation', *cput0)

        # Exact third-order transition moments also need third-order
        # singles.
        if (self.method == "adc(3)"
                and self.approx_trans_moments is False):
            from pyscf.pbc.adc.lib import MomentumContractions
            context = MomentumContractions(
                self, eris, t1=(t1_2, None), t2=(t2_1, t2_2))
            t1_3 = np.zeros_like(t1_2)
            for ki in range(nkpts):
                for term in SINGLES_AMPLITUDES_3:
                    value = context.contract(
                        term, {'i': ki, 'a': ki}, (1, -1))
                    if value is not None:
                        t1_3[ki] += value
                denominator = _get_epq(
                    [0, nocc, ki, mo_e_o, nonzero_opadding],
                    [0, nvir, ki, mo_e_v, nonzero_vpadding],
                    fac=[1.0, -1.0])
                t1_3[ki] /= denominator

    self.t1 = (t1_2, t1_3)
    self.t2 = (t2_1, t2_2)
    self.imds.t2_1_vvvv = t2_1_vvvv


def correlation_energy(self, eris=None):
    r"""Contract doubles with integrals and store the correlation energy.

    With the stored, k-normalized integrals,

    .. math::
        E_c = N_k^{-1} \sum_{k_i k_j k_a,ijab}
        t_{ij}^{ab} [2(ia|jb) - (ja|ib)].

    ADC(2)/ADC(2)-x use first-order doubles; ADC(3) also includes their
    second-order correction. Only one orbital block is read at a time.

    Args:
        eris (_ChemistsERIs, optional): Active-space integrals. If
            amplitudes are absent they are computed first. With
            if_corr=False, the stored and returned contribution is zero.

    Returns:
        float: Correlation energy in Hartree per primitive cell.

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
        >>> mykradcbase = KRADCBase(kmf)
        >>> with mykradcbase.ao2mo() as eris:
        ...     mykradcbase.amplitudes(eris)
        ...     energy = mykradcbase.correlation_energy(eris)
        >>> round(energy, 8)
        -0.00416766
    """
    if eris is None:
        eris = self.ao2mo()
    if self.t2 is None:
        self.amplitudes(eris)
    if not self.if_corr:
        self.e_corr = 0.0
        return self.e_corr
    # Sum direct and exchange contractions over conserving k triples.
    energy = 0.0
    available = (self.max_memory - lib.current_memory()[0]) * 1e6
    if 4 * self.t2[0].nbytes < available:
        amplitude = np.asarray(self.t2[0])
        if self.method == 'adc(3)':
            amplitude = amplitude + self.t2[1][:]
        ovov = np.asarray(eris.ovov)
        energy = 2 * np.einsum('xyzijab,xzyiajb->', amplitude, ovov)
        energy -= np.einsum('xyzijab,yzxjaib->', amplitude, ovov)
        self.e_corr = float(energy.real / self.nkpts)
        return self.e_corr
    for ki, kj, ka in kpts_helper.loop_kkk(self.nkpts):
        amplitude = self.t2[0][ki, kj, ka]
        if self.method == 'adc(3)':
            amplitude = amplitude + self.t2[1][ki, kj, ka]
        energy += 2 * einsum('ijab,iajb', amplitude, eris.ovov[ki, ka, kj])
        energy -= einsum('ijab,jaib', amplitude, eris.ovov[kj, ka, ki])
    self.e_corr = float(energy.real / self.nkpts)
    return self.e_corr


def _close_amp_scratch(self):
    r"""Release this instance's references to shared amplitude storage.

    Returns:
        None: Scratch storage closes after its last ADC owner releases it.
        Converted objects retain valid amplitudes when the source reruns
        or is deleted. Repeated cleanup is harmless.
    """
    self.__dict__.pop('_amp_h5file', None)
    self.__dict__.pop('_amp_tmpfile', None)
    self.__dict__.pop('_amp_storage', None)


def _contract_ladder(self, t_amp, vvvv, ka, kb, kc):
    r"""Contract a ground-state doubles block with a particle-particle
    ladder.

    For fixed momenta, multiply the flattened occupied-pair/virtual-pair
    amplitudes by conjugated virtual-integral slices. Reconstruct at most
    chunk_size virtual rows at a time when the integrals come from DF
    factors.

    Args:
        t_amp (ndarray): Doubles block, shape (nocc, nocc, nvir, nvir).
        vvvv (ndarray or indexable dataset): An ndarray is interpreted as
            five-axis Lvv factors, shape (nkpts, nkpts, naux, nvir, nvir).
            Otherwise use stored normalized four-virtual blocks with three
            leading k axes. Stored dense NumPy ERIs use the caller's
            separate
            incore contraction path rather than this factor-based branch.
        ka, kb, kc (int): Particle momenta; kd = kconserv[ka, kc, kb].

    Returns:
        ndarray: Ladder contribution of shape (nocc, nocc, nvir, nvir).
        Reconstructed DF integrals are divided by nkpts; stored blocks
        already
        have that normalization. The input amplitude is not modified.
    """

    nocc = self.nocc
    nmo = self.nmo
    nvir = nmo - nocc
    nkpts = self.nkpts
    kconserv = self.khelper.kconserv

    kd = kconserv[ka, kc, kb]
    t_amp = np.ascontiguousarray(t_amp.reshape(nocc * nocc, nvir * nvir))
    t = np.zeros((nocc, nocc, nvir, nvir), dtype=t_amp.dtype)
    chunk_size = self.chunk_size
    chunk_size = min(chunk_size, nvir)
    a = 0
    # Contract virtual pairs in chunks from either DF factors or disk.
    if isinstance(vvvv, np.ndarray):
        vv1 = vvvv[kc, ka]
        vv2 = vvvv[kd, kb]
        for p in range(0, nvir, chunk_size):
            vvvv_p = _ChemistsERIs.vvvv_df(vv1, vv2, p, chunk_size) / nkpts
            vvvv_p = vvvv_p.reshape(-1, nvir * nvir)
            k = vvvv_p.shape[0]
            t += np.dot(t_amp[:, a:a + k], vvvv_p.conj()).reshape(
                nocc, nocc, nvir, nvir)
            del vvvv_p
            a += k
    else:
        for p in range(0, nvir, chunk_size):
            vvvv_p = vvvv[ka, kb, kc, p:p + chunk_size, :, :, :].reshape(
                -1, nvir * nvir)
            k = vvvv_p.shape[0]
            t += np.dot(t_amp[:, a:a + k], vvvv_p.conj()).reshape(
                nocc, nocc, nvir, nvir)
            del vvvv_p
            a += k

    return t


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
