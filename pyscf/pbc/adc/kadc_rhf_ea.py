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
from pyscf.pbc.adc import kadc_ea_rdm, kadc_rhf_ea_stream
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_charged import _KRADCCharged
from pyscf.pbc.adc.kadc_tensor import einsum
from pyscf.pbc.lib import kpts_helper


class KRADCEA(_KRADCCharged):
    r"""Solve restricted periodic electron-attachment ADC in one-hole/particle
    sectors.

    Args:
        mf (KRHF, Cell or KRADCBase): Reference, periodic cell, or another ADC
            object. kernel() prepares reference amplitudes before solving
            roots. ADC conversion preserves common data and clears sector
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

    # Supply the one-particle and two-particle/one-hole blocks to the driver.

    _stream = kadc_rhf_ea_stream
    _pole_sign = 1

    @staticmethod
    def _pair_and_spectator(occupied, virtual):
        """EA pairs two particles with one spectator hole."""
        return virtual, occupied

    _extended_virtual_ladder = True

    def _worker_blocks(self):
        """Keep the particle coupling and higher-order EA ladder blocks."""
        blocks = {'ovvv', 'Lov', 'Lvv'}
        if self.method != 'adc(2)':
            blocks.update(('ovoo', 'ovvo', 'oovv', 'vvvv'))
        return blocks

    # Matrix rows have the phase of an outgoing configuration. Conjugate
    # contractions written in the opposite (incoming) orbital order.
    def _get_adc2_ham(self, eris, M=None):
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
        nkpts = self.nkpts
        kconserv = self.khelper.kconserv
        eris_ovov = eris.ovov
        M_ab = np.zeros_like(self._get_adc0_ham()) if M is None else M
        # Accumulate the doubles contribution at fixed external particle
        # momentum.
        for ka in range(nkpts):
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
        return M_ab

    def _get_adc3_ham(self, eris, M=None):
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
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        kconserv = self.khelper.kconserv
        log = logger.Logger(self.stdout, self.verbose)
        cput0 = logger.process_clock(), logger.perf_counter()
        eris_ovov = eris.ovov
        M_ab = np.zeros_like(self._get_adc0_ham()) if M is None else M
        eris_oovv = eris.oovv
        eris_ovvo = eris.ovvo

        t1_2 = self.t1[0]

        # Contract second-order singles with stored or reconstructed ovvv
        # blocks.
        for ka in range(nkpts):
            kb = ka
            for kl in range(nkpts):

                if eris.ovvv is None:
                    chunk_size = self.chunk_size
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

        cput0 = log.timer_debug1(
            'Completed M_ab ovvv ADC(3) calculation', *cput0)

        for ka in range(nkpts):
            kb = ka
            log.timer_debug1('start:t2_ijbc*v_acij||O(No^2*Nv^3*Nk^3)')
            # Dress the particle block with second-order doubles and ovov
            # integrals.
            for kl in range(nkpts):
                for km in range(nkpts):
                    kd = kconserv[km, ka, kl]

                    t2_1 = self.t2[0]
                    t2_2_lma = self.t2[1][kl, km, ka]
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'lmad,lbmd->ab',
                        t2_2_lma, eris_ovov[kl, kb, km]).conj()
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'lmad,ldmb->ab',
                        t2_2_lma, eris_ovov[kl, kd, km]).conj()
                    M_ab[ka] -= 0.5 * einsum(
                        'lmad,lbmd->ab',
                        t2_2_lma, eris_ovov[kl, kb, km]).conj()

                    t2_2_mla = self.t2[1][km, kl, ka]
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'mlad,lbmd->ab',
                        t2_2_mla, eris_ovov[kl, kb, km]).conj()
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'mlad,ldmb->ab',
                        t2_2_mla, eris_ovov[kl, kd, km]).conj()

                    t2_2_lmb = self.t2[1][kl, km, kb]
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'lmbd,lamd->ab',
                        t2_2_lmb.conj(), eris_ovov[kl, ka, km].conj()).conj()
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'lmbd,ldma->ab',
                        t2_2_lmb.conj(), eris_ovov[kl, kd, km].conj()).conj()
                    M_ab[ka] -= 0.5 * einsum(
                        'lmbd,lamd->ab',
                        t2_2_lmb.conj(), eris_ovov[kl, ka, km].conj()).conj()

                    t2_2_mlb = self.t2[1][km, kl, kb]
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'mlbd,mdla->ab',
                        t2_2_mlb.conj(), eris_ovov[km, kd, kl].conj()).conj()
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'mlbd,ldma->ab',
                        t2_2_mlb.conj(), eris_ovov[kl, kd, km].conj()).conj()
                    del t2_2_mlb

            log.timer_debug1('start:temp1_ovov*v_ovov||O(No^3*Nv^3*Nk^3)')
            # Form mixed intermediates from pairs of first-order doubles.
            for kn, ke, kd in kpts_helper.loop_kkk(nkpts):

                kl = kconserv[ke, kn, kd]
                km = kconserv[kb, kl, kd]
                temp_t2_v_1 = einsum(
                    'lned,mlbd->nemb',
                    t2_1[kl, kn, ke], t2_1[km, kl, kb].conj())
                M_ab[ka] -= 0.5 * einsum(
                    'nemb,nmae->ab',
                    temp_t2_v_1, eris_oovv[kn, km, ka]).conj()
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nemb,neam->ab',
                    temp_t2_v_1, eris_ovvo[kn, ke, ka]).conj()
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nema,nebm->ab',
                    temp_t2_v_1, eris_ovvo[kn, ke, kb])
                M_ab[ka] -= 0.5 * einsum(
                    'nema,nmbe->ab',
                    temp_t2_v_1, eris_oovv[kn, km, kb])
                del temp_t2_v_1

                temp_t2_v_1 = einsum(
                    'nled,lmbd->mbne',
                    t2_1[kn, kl, ke], t2_1[kl, km, kb].conj())
                M_ab[ka] -= 0.5 * einsum(
                    'mbne,nmae->ab',
                    temp_t2_v_1, eris_oovv[kn, km, ka]).conj()
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'mbne,neam->ab',
                    temp_t2_v_1, eris_ovvo[kn, ke, ka]).conj()
                M_ab[ka] -= 0.5 * einsum(
                    'mane,nmbe->ab',
                    temp_t2_v_1, eris_oovv[kn, km, kb])
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'mane,nebm->ab',
                    temp_t2_v_1, eris_ovvo[kn, ke, kb])
                del temp_t2_v_1

                temp_t2_v_2 = einsum(
                    'nled,mlbd->nemb',
                    t2_1[kn, kl, ke], t2_1[km, kl, kb].conj())
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nemb,nmae->ab',
                    temp_t2_v_2, eris_oovv[kn, km, ka]).conj()
                M_ab[ka] -= 0.5 * 4.0 * einsum(
                    'nemb,neam->ab',
                    temp_t2_v_2, eris_ovvo[kn, ke, ka]).conj()
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nema,nmbe->ab',
                    temp_t2_v_2, eris_oovv[kn, km, kb])
                M_ab[ka] -= 0.5 * 4.0 * einsum(
                    'nema,nebm->ab',
                    temp_t2_v_2, eris_ovvo[kn, ke, kb])
                del temp_t2_v_2

                temp_t2_v_3 = einsum(
                    'lned,lmbd->nemb',
                    t2_1[kl, kn, ke], t2_1[kl, km, kb].conj())
                M_ab[ka] -= 0.5 * einsum(
                    'nemb,neam->ab',
                    temp_t2_v_3, eris_ovvo[kn, ke, ka]).conj()
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nemb,nmae->ab',
                    temp_t2_v_3, eris_oovv[kn, km, ka]).conj()
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nema,nmbe->ab',
                    temp_t2_v_3, eris_oovv[kn, km, kb])
                M_ab[ka] -= 0.5 * einsum(
                    'nema,nebm->ab',
                    temp_t2_v_3, eris_ovvo[kn, ke, kb])
                del temp_t2_v_3

            log.timer_debug1('start:temp2_oo*v_ovov||O(No^3*Nv^2*Nk^3)')
            # Trace the doubles pairs over both virtual indices.
            for kn, ke, kd in kpts_helper.loop_kkk(nkpts):
                kl = kconserv[ke, kn, kd]
                km = kconserv[ke, kl, kd]
                temp_t2_v_8 = einsum(
                    'lned,mled->mn',
                    t2_1[kl, kn, ke], t2_1[km, kl, ke].conj())
                M_ab[ka] += 2. * einsum(
                    'mn,nmab->ab',
                    temp_t2_v_8, eris_oovv[kn, km, ka]).conj()
                M_ab[ka] -= einsum(
                    'mn,nbam->ab',
                    temp_t2_v_8, eris_ovvo[kn, kb, ka]).conj()
                del temp_t2_v_8

                temp_t2_v_9 = einsum(
                    'nled,mled->mn',
                    t2_1[kn, kl, ke], t2_1[km, kl, ke].conj())
                M_ab[ka] -= 4. * einsum(
                    'mn,nmab->ab',
                    temp_t2_v_9, eris_oovv[kn, km, ka]).conj()
                M_ab[ka] += 2. * einsum(
                    'mn,nbam->ab',
                    temp_t2_v_9, eris_ovvo[kn, kb, ka]).conj()
                del temp_t2_v_9

            log.timer_debug1('start:Mab vvvv||O(No^2*Nv^3*Nk^3)')
            # Reuse the particle-particle ladder from the amplitude
            # calculation.
            for km in range(nkpts):
                for kl in range(nkpts):
                    kf = kconserv[km, ka, kl]
                    temp_t2 = self.imds.t2_1_vvvv
                    t2_1_mla = self.t2[0][km, kl, ka]
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'mlaf,mlbf->ab',
                        t2_1_mla, temp_t2[km, kl, kb].conj()).conj()
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'mlaf,lmbf->ab',
                        t2_1_mla, temp_t2[kl, km, kb].conj()).conj()
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'mlaf,mlfb->ab',
                        t2_1_mla, temp_t2[km, kl, kf].conj()).conj()
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'mlaf,lmfb->ab',
                        t2_1_mla, temp_t2[kl, km, kf].conj()).conj()
                    M_ab[ka] -= 0.5 * einsum(
                        'mlaf,mlbf->ab',
                        t2_1_mla, temp_t2[km, kl, kb].conj()).conj()
                    del t2_1_mla

                    t2_1_lma = self.t2[0][kl, km, ka]
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'lmaf,mlbf->ab',
                        t2_1_lma, temp_t2[km, kl, kb].conj()).conj()
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'lmaf,lmbf->ab',
                        t2_1_lma, temp_t2[kl, km, kb].conj()).conj()
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'lmaf,mlfb->ab',
                        t2_1_lma, temp_t2[km, kl, kf].conj()).conj()
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'lmaf,lmfb->ab',
                        t2_1_lma, temp_t2[kl, km, kf].conj()).conj()
                    del t2_1_lma

                    kd = kconserv[km, ka, kl]
                    t2_1_mlb = self.t2[0][km, kl, kb]
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'mlad,mlbd->ab',
                        temp_t2[km, kl, ka].conj(), t2_1_mlb)
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'lmad,mlbd->ab',
                        temp_t2[kl, km, ka].conj(), t2_1_mlb)
                    M_ab[ka] -= 0.5 * einsum(
                        'mlad,mlbd->ab',
                        temp_t2[km, kl, ka].conj(), t2_1_mlb)

                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'lmad,mlbd->ab',
                        temp_t2[kl, km, ka].conj(), t2_1_mlb)
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'mlad,mlbd->ab',
                        temp_t2[km, kl, ka].conj(), t2_1_mlb)
                    del t2_1_mlb

                    t2_1_lmb = self.t2[0][kl, km, kb]
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'mlad,lmbd->ab',
                        temp_t2[km, kl, ka].conj(), t2_1_lmb)
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'lmad,lmbd->ab',
                        temp_t2[kl, km, ka].conj(), t2_1_lmb)

                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'lmad,lmbd->ab',
                        temp_t2[kl, km, ka].conj(), t2_1_lmb)
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'mlad,lmbd->ab',
                        temp_t2[km, kl, ka].conj(), t2_1_lmb)
                    del temp_t2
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
                        self._add_virtual_density(
                            M_ab[ka], eris, density, ka, ke)
        return M_ab

    def _add_virtual_density(self, target, eris, density, ka, ke):
        """Contract the ADC(3) virtual density into one particle block.

        The external momenta coincide, as do the density momenta. Read
        one virtual slice at a time for disk and density-fitted integrals.
        Both contributions are conjugated into the outgoing-row convention.
        """
        incore = isinstance(eris.vvvv, np.ndarray)
        chunk = self.nvir if incore else min(self.chunk_size, self.nvir)
        for start in range(0, self.nvir, chunk):
            rows = slice(start, start + chunk)
            if eris.vvvv is None:
                direct = _ChemistsERIs.vvvv_df(
                    eris.Lvv[ka, ka], eris.Lvv[ke, ke], start, chunk)
                direct /= self.nkpts
            else:
                direct = eris.vvvv[ka, ke, ka, rows]
            target[rows] += einsum('ef,aebf->ab', density, direct).conj()
            del direct
            if eris.vvvv is None:
                exchange = _ChemistsERIs.vvvv_df(
                    eris.Lvv[ka, ke], eris.Lvv[ke, ka], start, chunk)
                exchange /= self.nkpts
            else:
                exchange = eris.vvvv[ka, ke, ke, rows]
            target[rows] -= 0.5 * einsum(
                'ef,aefb->ab', density, exchange).conj()
            del exchange

    @staticmethod
    def _apply_base(context, kb, kd, r1, r2, sigma1, sigma2):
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

    @staticmethod
    def _apply_doubles(context, kx, ky, kj, r2, sigma2):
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

    @staticmethod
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

    def get_trans_moments_orbital(self, orb, kshift):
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
        method = self.method
        nkpts = self.nkpts
        nocc = self.nocc
        nvir = self.nvir
        t2_1 = self.t2[0]

        idn_vir = np.identity(nvir)

        T1 = np.zeros(nvir, dtype=np.complex128)
        T2 = np.zeros((nkpts, nkpts, nocc, nvir, nvir), dtype=np.complex128)

        # Build the leading one-particle and two-particle/one-hole terms.
        if orb < nocc:

            if (self.approx_trans_moments is False or self.method == "adc(3)"):
                t1_2 = self.t1[0]
                T1 -= t1_2[kshift][orb, :]

            for kj in range(nkpts):
                for ka in range(nkpts):
                    kb = self.khelper.kconserv[kj, ka, kshift]
                    ki = self.khelper.kconserv[ka, kj, kb]

                    t2_1_t = t2_1[ki, kj, ka].transpose(1, 0, 2, 3)
                    T2[kj, ka] -= t2_1_t[:, orb, :, :]

        else:

            T1 += idn_vir[(orb - nocc), :]
            for kk in range(nkpts):
                for kc in range(nkpts):
                    kl = self.khelper.kconserv[kc, kk, kshift]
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

        # Include second-order doubles in the higher-order transitions.
        if (self.method == 'adc(2)-x' and self.approx_trans_moments is False
            or self.method == 'adc(3)'):
            t2_2 = self.t2[1]

            if orb < nocc:

                for kj in range(nkpts):
                    for ka in range(nkpts):
                        kb = self.khelper.kconserv[kj, ka, kshift]
                        ki = self.khelper.kconserv[ka, kj, kb]

                        t2_2_t = t2_2[ki, kj, ka].transpose(1, 0, 2, 3)

                        T2[kj, ka] -= t2_2_t[:, orb, :, :]

        # Dress the one-particle transition at third order.
        if (method == 'adc(3)'):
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
                        kl = self.khelper.kconserv[kc, kk, kshift]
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

            del t2_2
        del t2_1

        if orb >= nocc:
            # Project from the configuration column onto the orbital row.
            T1 = T1.conj()

        return self._transition_vector(kshift, T1, T2)

    make_rdm1_eigenvectors = kadc_ea_rdm.make_rdm1_eigenvectors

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
