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
import time

import numpy as np

from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc.adc import kadc_ea_rdm
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_batch import gather
from pyscf.pbc.adc.kadc_charged import _KRADCCharged, charged_diagonal
from pyscf.pbc.adc.kadc_tensor import start_sigma
from pyscf.pbc.adc.lib import check_implemented, einsum
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import padding_k_idx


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
        mask_frozen_ea: Replace inactive padding in charged vector blocks by a
            constant.
        ea_contract_r_vvvv: Contract one EA doubles block with a virtual-
            particle ladder.
        get_trans_moments_orbital: Build the effective electron-attachment
            transition vector for one MO.
        make_rdm1_eigenvectors_slow: Evaluate the retained explicit-loop
            charged density expression.
        make_rdm1_eigenvectors: Contract left/right charged vectors into an
            active MO density.

    Examples:
        Create the two-k-point helium reference below; lattice vectors
        are in Angstrom and energies are in Hartree:

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import kadc_rhf
        >>> from pyscf.pbc.adc.kadc_rhf import KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcea = kadc_rhf.KRADCEA(kmf).run(0)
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

    _pole_sign = 1

    def _get_adc0_ham(self):
        r"""Return the zeroth-order EA orbital-energy intermediate.

        The ADC effective Hamiltonian is conventionally denoted M; see
        doi:10.1063/1.5131771. M_ab is its zeroth-order singles intermediate;
        the physical EA singles block uses the returned intermediate.

        Returns:
            ndarray: Diagonal canonical virtual energies in Hartree, shape
            (nkpts, nvir, nvir). Frozen orbitals are excluded and padding
            follows e_vir. Higher-order corrections are supplied by the other
            _get_adc*_ham helpers.
        """
        M_ab = np.zeros(
            (self.nkpts, self.nvir, self.nvir),
            dtype=self.padded_coeff.dtype)
        indices = np.arange(self.nvir)
        M_ab[:, indices, indices] = self.e_vir
        return M_ab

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

    def get_diag(self, kshift, M_ab=None, eris=None):
        r"""Construct the electron-attachment Davidson diagonal.

        Singles use the diagonal of M_ab[kshift]. Doubles use the zeroth-order
        difference :math:`\epsilon_a+\epsilon_b-\epsilon_i`. Higher-order
        doubles interactions remain in matvec(). Inactive padded components
        receive a large positive energy so they do not seed low-energy roots.

        Args:
            kshift (int): Charged momentum sector.
            M_ab (ndarray, optional): Singles intermediate of shape (nkpts,
                nvir, nvir). None builds it with get_imds(eris=eris).
            eris (_ChemistsERIs, optional): Open active-space integrals
                forwarded when the singles intermediate must be built.

        Returns:
            ndarray: Flat singles-then-doubles diagonal in Hartree, of length
            vector_size(). Its dtype combines the singles intermediate and
            orbital energies, retaining real or complex and single or double
            precision as supplied. The doubles view has shape doubles_shape; no
            second full doubles array is allocated in the unpadded case.

        Examples:
            A two-k-point model makes the orbital-energy differences explicit
            without running SCF. Each k point has one occupied and one virtual
            orbital. The supplied singles intermediate includes an illustrative
            correction to the canonical energy:

            >>> import numpy as np
            >>> from types import SimpleNamespace
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEA
            >>> kconserv = np.fromfunction(
            ...     lambda p, q, r: (p - q + r) % 2, (2, 2, 2), dtype=int)
            >>> model = SimpleNamespace(
            ...     method='adc(2)', verbose=0, stdout=None, nkpts=2,
            ...     n_singles=1, doubles_shape=(2, 2, 1, 1, 1),
            ...     vector_size=lambda: 5,
            ...     e_occ=np.array([[-0.8], [-0.5]]),
            ...     e_vir=np.array([[0.2], [0.4]]),
            ...     khelper=SimpleNamespace(kconserv=kconserv),
            ...     frozen=None, nmo=2,
            ...     mo_coeff=np.repeat(np.eye(2)[None], 2, axis=0))
            >>> singles_ham = np.array([0.3, 0.5]).reshape(2, 1, 1)
            >>> diagonal = KRADCEA.get_diag(model, 0, M_ab=singles_ham)
            >>> diagonal.round(2).tolist()
            [0.3, 1.2, 1.6, 1.1, 1.1]
        """
        return charged_diagonal(
            self, kshift, M_ab, eris, self.e_vir, self.e_occ,
            KRADCEA._pole_sign)

    @staticmethod
    def _apply_base(ctx, kb, kd, r1, r2, sigma1, sigma2):
        """Couple a particle to two particles and one hole.

        Args:
            ctx (MomentumContractions): Integrals, energies and mesh maps.
            kb, kd (ndarray): Equal-length vectors of free mesh indices.
            r1 (ndarray): Trial singles of length nvir.
            r2 (ndarray): Trial doubles (nkpts, nkpts, nocc, nvir, nvir).
            sigma1 (ndarray): Writable singles, accumulated in place.
            sigma2 (ndarray): Writable doubles with the same axes as r2.

        Returns:
            None: Initialize each selected doubles row exactly once.
        """
        contract = ctx.contract_batch
        ka = np.full_like(kb, ctx.kshift)
        ki = ctx.kconserv[kb, ka, kd]
        direct = gather(ctx, 'ovvv', (ki, kd, ka))
        exchange = gather(ctx, 'ovvv', (ki, kb, ka)).swapaxes(2, 4)
        sigma1 += contract(
            'tidab,tibd->a', (2 * direct - exchange).conj(), r2[ki, kb])
        e_occ, e_vir = ctx.data['eo'], ctx.data['ev']
        energy_gap = (e_vir[kb, None, :, None] + e_vir[kd, None, None, :]
                - e_occ[ki, :, None, None])
        sigma2[ki, kb] = energy_gap * r2[ki, kb] + contract(
            'tidab,a->tibd', direct, r1)

    @staticmethod
    def _apply_doubles(ctx, kx, ky, kj, r2, sigma2):
        """Particle ladder and particle-hole terms of the EA doubles action.

        Args:
            ctx (MomentumContractions): Integrals, energies and mesh maps.
            kx, ky, kj (ndarray): Equal-length vectors of free mesh indices.
            r2 (ndarray): Trial doubles (nkpts, nkpts, nocc, nvir, nvir).
            sigma2 (ndarray): Writable doubles with the same axes as r2.

        Returns:
            None: Sum repeated rows over the internal momentum.
        """
        contract, conserve = ctx.contract_batch, ctx.kconserv
        ki = conserve[ky, ctx.kshift, kx]
        kw = conserve[kx, kj, ky]
        ladder = gather(ctx, 'vvvv', (kx, ky, kw))
        block = contract('txywz,tiwz->tixy', ladder.conj(), r2[ki, kw])
        kz = conserve[ky, ki, kj]
        ovvo = gather(ctx, 'ovvo', (ki, ky, kz))
        block -= contract('tiyzj,tjzx->tixy', ovvo, r2[kj, kz])
        block += 2 * contract('tiyzj,tjxz->tixy', ovvo, r2[kj, kx])
        block -= contract(
            'tijzy,tjxz->tixy', gather(ctx, 'oovv', (ki, kj, kz)), r2[kj, kx])
        kz = conserve[kj, ki, kx]
        block -= contract(
            'tijzx,tjzy->tixy', gather(ctx, 'oovv', (ki, kj, kz)), r2[kj, kz])
        np.add.at(sigma2, (ki, kx), block)

    @staticmethod
    def _apply_third(ctx, kx, ky, kh, r1, r2, sigma1, sigma2):
        """Second-order singles-doubles couplings for EA-ADC(3).

        Args:
            ctx (MomentumContractions): Integrals, energies and mesh maps.
            kx, ky, kh (ndarray): Equal-length vectors of free mesh indices.
            r1 (ndarray): Trial singles of length nvir.
            r2 (ndarray): Trial doubles (nkpts, nkpts, nocc, nvir, nvir).
            sigma1 (ndarray): Writable singles, accumulated in place.
            sigma2 (ndarray): Writable doubles with the same axes as r2.

        Returns:
            None: Add both directions of the dressed coupling.
        """
        contract, conserve = ctx.contract_batch, ctx.kconserv
        ki = conserve[ky, ctx.kshift, kx]
        km = conserve[kx, kh, ky]
        ka = conserve[km, ki, kh]
        direct = gather(ctx, 't2_1', (kh, km, kx))
        exchange = gather(ctx, 't2_1', (km, kh, kx)).swapaxes(1, 2)
        r2_diff = r2[ki, kx] - r2[ki, ky].swapaxes(2, 3)
        pair = contract('thmxy,tixy->tihm', direct, r2[ki, kx])
        antisym = 0.25 * contract(
            'thmxy,tixy->tihm', direct - exchange, r2_diff)
        ovoo = gather(ctx, 'ovoo', (kh, ka, km))
        sigma1 += contract('tihm,thami->a', pair + antisym, ovoo)
        sigma1 -= contract(
            'tihm,tmahi->a', antisym, gather(ctx, 'ovoo', (km, ka, kh)))
        occupied = contract('a,thami->thmi', r1, ovoo.conj())
        block = contract('thmi,thmxy->tixy', occupied, direct.conj())

        # Group contributions with the same virtual pair after relabeling x,y.
        kd = conserve[ki, ky, kh]
        ka = conserve[kx, kd, kh]
        t2_block = gather(ctx, 't2_1', (ki, kh, ky))
        swapped = gather(ctx, 't2_1', (kh, ki, ky))
        t2_diff = t2_block - swapped.swapaxes(1, 2)
        mixed = contract('tihyd,tixy->thxd', t2_diff, r2_diff)
        mixed += contract(
            'thidy,tixy->thxd', gather(ctx, 't2_1', (kh, ki, kd)), r2[ki, kx])
        forward = contract('tihyd,tixy->thxd', t2_diff, r2[ki, kx])
        forward += contract('tihyd,tixy->thxd', t2_block, r2_diff)
        reverse = contract(
            'tihdy,tiyx->thxd', gather(ctx, 't2_1', (ki, kh, kd)), r2[ki, ky])
        reverse += contract('thiyd,tiyx->thxd', swapped, r2[ki, ky])
        ovvv = gather(ctx, 'ovvv', (kh, kd, kx))
        exchange = gather(ctx, 'ovvv', (kh, ka, kx))
        sigma1 += contract('thxd,thdxa->a', mixed + forward, ovvv)
        sigma1 -= contract('thxd,thaxd->a', mixed + 0.5 * reverse, exchange)

        # Conjugate ground tensors only. The action is linear in r1.
        left = contract('thdxa,a->thxd', ovvv.conj(), r1)
        right = contract('thaxd,a->thxd', exchange.conj(), r1)
        t2_block = gather(ctx, 't2_1', (kh, ki, kd))
        block += contract('thxd,thidy->tixy', left - right, t2_block.conj())
        t2_diff = (gather(ctx, 't2_1', (ki, kh, ky))
                - gather(ctx, 't2_1', (ki, kh, kd)).swapaxes(3, 4))
        block += contract('thxd,tihyd->tixy', left, t2_diff.conj())
        kd = conserve[kh, ctx.kshift, ky]
        ka = conserve[ky, kd, kh]
        other = gather(ctx, 'ovvv', (kh, ka, ky))
        right = contract('thayd,a->thyd', other.conj(), r1)
        t2_block = gather(ctx, 't2_1', (kh, ki, kx))
        block -= contract('thyd,thixd->tixy', right, t2_block.conj())
        np.add.at(sigma2, (ki, kx), block)

    def matvec(self, kshift, M_ab=None, eris=None):
        r"""Return a callable applying the electron-attachment effective
        Hamiltonian.

        The callable evaluates :math:`\sigma=M(k)r` with the requested ADC
        order, retaining independent k axes instead of forming a dense matrix.
        Its doubles block has shape (nkpts, nkpts, nocc, nvir, nvir); the
        independent k axes are
        (k_i, k_a), the orbital axes are (i, a, b), and k_b = kconserv[kshift,
        k_a, k_i].

        Args:
            kshift (int): Charged momentum sector.
            M_ab (ndarray, optional): Singles intermediate from get_imds().
                With None, build it internally using a new transformation.
            eris (_ChemistsERIs, optional): Integral container required when
                applying the returned action. Use gen_matvec() to arrange an
                automatic transformation and consistent intermediates.

        Returns:
            callable: Function accepting a one-dimensional vector of length
            vector_size() and returning an independent complex sigma vector
            of the same length. Supplied integral scratch files must stay open.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import kadc_rhf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEA
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcea = kadc_rhf.KRADCEA(kmf).run(0)
            >>> with mykradcea.ao2mo() as eris:
            ...     action = mykradcea.matvec(
            ...         0, mykradcea.get_imds(eris), eris)
            ...     sigma = action(np.ones(mykradcea.vector_size()))
            >>> sigma.shape
            (5,)
        """
        return self._charged_action(kshift, M_ab, eris)

    def _stream_action(self, kshift, M_ab, eris, madelung):
        """Build the memory-bounded EA action from orbital slices."""
        method = self.method
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        kconserv = self.khelper.kconserv
        e_occ, e_vir = self.e_occ, self.e_vir
        singles_shape = self.singles_shape
        doubles_shape = self.doubles_shape

        def sigma_(r):
            r"""Apply the captured electron-attachment Hamiltonian to one trial
            vector.

            Args:
                r (ndarray): Flat vector of length vector_size(), ordered as
                    one-particle amplitudes followed by the C-flattened
                    two-particle/one-hole block. The input is not modified.

            Returns:
                ndarray: Complex sigma vector :math:`M(k)r`, including the
                captured
                singles intermediate and the method-dependent coupling/doubles
                contractions. The k sector and integral owner are closure
                state.
            """
            cput0 = (time.process_time(), time.time())
            log = logger.Logger(self.stdout, self.verbose)

            sigma, r1, r2, s1, s2 = start_sigma(
                M_ab[kshift], r, singles_shape, doubles_shape,
                np.result_type(M_ab, r, complex), zero_doubles=True)

            # Couple one-particle and two-particle/one-hole configurations.
            for kb in range(nkpts):
                for kc in range(nkpts):
                    ki = kconserv[kb, kshift, kc]
                    if eris.ovvv is None:
                        chunk_size = self.chunk_size
                        chunk_size = min(chunk_size, nocc)
                        a = 0
                        for p in range(0, nocc, chunk_size):
                            eris_ovvv = (_ChemistsERIs.ovvv_df(
                                eris.Lov[ki, kc],
                                eris.Lvv[kshift, kb],
                                p,
                                chunk_size).reshape(-1, nvir, nvir, nvir) /
                                nkpts)
                            k = eris_ovvv.shape[0]
                            s1 += 2. * einsum(
                                'icab,ibc->a',
                                eris_ovvv.conj(), r2[ki, kb, a:a + k])
                            s2[ki, kb, a:a + k] += einsum(
                                'icab,a->ibc',
                                eris_ovvv, r1)
                            del eris_ovvv

                            eris_ovvv = (_ChemistsERIs.ovvv_df(
                                eris.Lov[ki, kb],
                                eris.Lvv[kshift, kc],
                                p,
                                chunk_size).reshape(-1, nvir, nvir, nvir) /
                                nkpts)
                            s1 -= einsum(
                                'ibac,ibc->a',
                                eris_ovvv.conj(), r2[ki, kb, a:a + k])
                            del eris_ovvv
                            a += k
                    else:
                        direct = eris.ovvv[ki, kc, kshift]
                        exchange = eris.ovvv[ki, kb, kshift]
                        s1 += 2 * einsum(
                            'icab,ibc->a',
                            direct.conj(), r2[ki, kb])
                        s1 -= einsum(
                            'ibac,ibc->a',
                            exchange.conj(), r2[ki, kb])
                        s2[ki, kb] += einsum('icab,a->ibc', direct, r1)

                    # Apply the independent-orbital energies to the EA doubles.
                    s2[ki, kb] -= einsum('i,ibc->ibc', e_occ[ki], r2[ki, kb])
                    s2[ki, kb] += einsum('b,ibc->ibc', e_vir[kb], r2[ki, kb])
                    s2[ki, kb] += einsum('c,ibc->ibc', e_vir[kc], r2[ki, kb])

            # ADC(2)-x and ADC(3) also couple distinct doubles configurations.
            if (method == "adc(2)-x" or method == "adc(3)"):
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
                                s2[ki, kx] += np.dot(
                                    r2_1[ki, kw],
                                    eris_vvvv[kx, ky, kw].T.conj(),
                                ).reshape(nocc, nvir, nvir)
                            elif eris.vvvv is None:
                                s2[ki, kx] += self.ea_contract_r_vvvv(
                                    r2[ki, kw], eris.Lvv, kx, ky, kw)
                            else:
                                s2[ki, kx] += self.ea_contract_r_vvvv(
                                    r2[ki, kw], eris.vvvv, kx, ky, kw)
                        for kj in range(nkpts):
                            kz = kconserv[ky, ki, kj]
                            s2[ki, kx] -= 0.5 * einsum(
                                'iyzj,jzx->ixy',
                                eris_ovvo[ki, ky, kz], r2[kj, kz])
                            s2[ki, kx] += einsum(
                                'iyzj,jxz->ixy',
                                eris_ovvo[ki, ky, kz], r2[kj, kx])
                            s2[ki, kx] -= 0.5 * einsum(
                                'ijzy,jxz->ixy',
                                eris_oovv[ki, kj, kz], r2[kj, kx])

                            kz = kconserv[kj, ki, kx]
                            s2[ki, kx] -= 0.5 * einsum(
                                'ijzx,jzy->ixy',
                                eris_oovv[ki, kj, kz], r2[kj, kz])

                            kw = kconserv[kj, ki, kx]
                            s2[ki, kx] -= 0.5 * einsum(
                                'ijwx,jwy->ixy',
                                eris_oovv[ki, kj, kw], r2[kj, kw])

                            kw = kconserv[kj, ki, ky]
                            s2[ki, kx] -= 0.5 * einsum(
                                'ijwy,jxw->ixy',
                                eris_oovv[ki, kj, kw], r2[kj, kx])
                            s2[ki, kx] += einsum(
                                'iywj,jxw->ixy',
                                eris_ovvo[ki, ky, kw], r2[kj, kx])
                            s2[ki, kx] -= 0.5 * einsum(
                                'iywj,jwx->ixy',
                                eris_ovvo[ki, ky, kw], r2[kj, kw])

                if madelung is not None:
                    s2 -= madelung * r2
            if (method == "adc(3)"):

                eris_ovoo = eris.ovoo

                # Dress the singles-doubles coupling with ground-state
                # amplitudes.
                t2_1 = self.t2[0]

                for kz in range(nkpts):
                    for kw in range(nkpts):
                        kj = kconserv[kw, kshift, kz]

                        for kl in range(nkpts):
                            km = kconserv[kw, kl, kz]
                            t2_1_lmz = self.t2[0][kl, km, kz]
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

                            t2_1_mlz = self.t2[0][km, kl, kz]
                            temp -= 0.25 * einsum(
                                'mlzw,jzw->jlm',
                                t2_1_mlz, r2[kj, kz])
                            temp += 0.25 * einsum(
                                'mlzw,jwz->jlm',
                                t2_1_mlz, r2[kj, kw])
                            del t2_1_mlz

                            s1 += einsum(
                                'jlm,lamj->a',
                                temp, eris_ovoo[kl, ka, km])
                            s1 -= einsum(
                                'jlm,malj->a',
                                temp, eris_ovoo[km, ka, kl])
                            s1 += einsum(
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
                            s2[ki, kx] += einsum(
                                'lmi,lmxy->ixy',
                                temp, t2_1[kl, km, kx].conj())
                            del temp

                for kz in range(nkpts):
                    for kw in range(nkpts):
                        kj = kconserv[kz, kshift, kw]
                        for kl in range(nkpts):
                            kd = kconserv[kj, kw, kl]
                            t2_1_jlw = self.t2[0][kj, kl, kw]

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

                            t2_1_ljw = self.t2[0][kl, kj, kw]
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
                                chunk_size = (self.chunk_size)
                                chunk_size = min(chunk_size, nocc)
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

                                    s1 += 0.5 * einsum(
                                        'lzd,ldza->a',
                                        temp_s_a[a:a + k], eris_ovvv)
                                    s1 += 0.5 * einsum(
                                        'lzd,ldza->a',
                                        temp_t2_r2_1[a:a + k], eris_ovvv)
                                    del eris_ovvv

                                    eris_ovvv = _ChemistsERIs.ovvv_df(
                                        eris.Lov[kl, ka],
                                        eris.Lvv[kz, kd],
                                        p,
                                        chunk_size).reshape(
                                        -1, nvir, nvir, nvir) / nkpts
                                    s1 -= 0.5 * einsum(
                                        'lzd,lazd->a',
                                        temp_s_a[a:a + k], eris_ovvv)
                                    s1 -= 0.5 * einsum(
                                        'lzd,lazd->a',
                                        temp_t2_r2_4[a:a + k], eris_ovvv)
                                    del eris_ovvv
                                    a += k
                            else:
                                ka = kconserv[kz, kd, kl]
                                eris_ovvv = eris.ovvv
                                s1 += 0.5 * einsum(
                                    'lzd,ldza->a',
                                    temp_s_a, eris_ovvv[kl, kd, kz])
                                s1 += 0.5 * einsum(
                                    'lzd,ldza->a',
                                    temp_t2_r2_1, eris_ovvv[kl, kd, kz])

                                s1 -= 0.5 * einsum(
                                    'lzd,lazd->a',
                                    temp_s_a, eris_ovvv[kl, ka, kz])
                                s1 -= 0.5 * einsum(
                                    'lzd,lazd->a',
                                    temp_t2_r2_4, eris_ovvv[kl, ka, kz])
                                del eris_ovvv
                            del temp_s_a
                            del temp_t2_r2_1
                            del temp_t2_r2_4

                for kz in range(nkpts):
                    for kw in range(nkpts):
                        kj = kconserv[kz, kshift, kw]
                        for kl in range(nkpts):
                            kd = kconserv[kj, kz, kl]
                            t2_1_jlz = self.t2[0][kj, kl, kz]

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

                            t2_1_ljz = self.t2[0][kl, kj, kz]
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
                                chunk_size = (self.chunk_size)
                                chunk_size = min(chunk_size, nocc)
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
                                    s1 -= 0.5 * einsum(
                                        'lwd,ldwa->a',
                                        temp_s_a_1[a:a + k], eris_ovvv)
                                    s1 -= 0.5 * einsum(
                                        'lwd,ldwa->a',
                                        temp_t2_r2_2[a:a + k], eris_ovvv)
                                    del eris_ovvv

                                    eris_ovvv = _ChemistsERIs.ovvv_df(
                                        eris.Lov[kl, ka],
                                        eris.Lvv[kw, kd],
                                        p,
                                        chunk_size).reshape(
                                        -1, nvir, nvir, nvir) / nkpts
                                    s1 += 0.5 * einsum(
                                        'lwd,lawd->a',
                                        temp_s_a_1[a:a + k], eris_ovvv)
                                    s1 += 0.5 * einsum(
                                        'lwd,lawd->a',
                                        temp_t2_r2_3[a:a + k], eris_ovvv)
                                    del eris_ovvv
                                    a += k

                            else:
                                ka = kconserv[kw, kd, kl]
                                eris_ovvv = eris.ovvv
                                s1 -= 0.5 * einsum(
                                    'lwd,ldwa->a',
                                    temp_s_a_1, eris_ovvv[kl, kd, kw])
                                s1 += 0.5 * einsum(
                                    'lwd,lawd->a',
                                    temp_s_a_1, eris_ovvv[kl, ka, kw])

                                s1 -= 0.5 * einsum(
                                    'lwd,ldwa->a',
                                    temp_t2_r2_2, eris_ovvv[kl, kd, kw])
                                s1 += 0.5 * einsum(
                                    'lwd,lawd->a',
                                    temp_t2_r2_3, eris_ovvv[kl, ka, kw])
                                del eris_ovvv

                            del temp_s_a_1
                            del temp_t2_r2_2
                            del temp_t2_r2_3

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
                                chunk_size = (self.chunk_size)
                                chunk_size = min(chunk_size, nocc)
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
                            s2[ki, kx] += einsum(
                                'lxd,lidy->ixy',
                                temp_1_1, t2_1[kl, ki, kd].conj())
                            s2[ki, kx] += einsum(
                                'lxd,ilyd->ixy',
                                temp_2_1, t2_1[ki, kl, ky].conj())
                            s2[ki, kx] -= einsum(
                                'lxd,ildy->ixy',
                                temp_2_1, t2_1[ki, kl, kd].conj())

                            kd = kconserv[kl, kx, ki]
                            s2[ki, kx] += einsum(
                                'lyd,lixd->ixy',
                                temp, t2_1[kl, ki, kx].conj())
                            del temp
                            del temp_1_1
                            del temp_2_1

            log.timer_debug1('completed sigma vector calculation', *cput0)
            return sigma
        return sigma_

    def mask_frozen_ea(self, v1, v2, kshift, const=LARGE_DENOM):
        r"""Replace inactive padding in charged vector blocks by a constant.

        The KMP2 padding maps identify the physical active indices remaining
        after frozen-orbital selection. Both orbital indices and the conserved
        k partner are checked for the two-particle/one-hole block.

        Args:
            v1 (ndarray): Singles vector of shape (nvir,).
            v2 (ndarray): Doubles tensor of shape (nkpts, nkpts, nocc, nvir,
                nvir).
            kshift (int): Sector determining the missing fourth momentum.
            const (scalar): Value for inactive components. The default is
                LARGE_DENOM for the EA preconditioner;
                use zero to mask input guesses.

        Returns:
            tuple[ndarray, ndarray]: Independent masked singles and doubles,
            with the original shapes and dtypes. Neither input is modified.

        Examples:
            For EA singles and doubles, ``solver.mask_frozen_ea(s, d, 0, 0)``
            zeros padded entries at the first k point.
        """
        nkpts = self.nkpts
        kconserv = self.khelper.kconserv

        # Get location of padded elements in occupied and virtual space
        nonzero_opadding, nonzero_vpadding = padding_k_idx(self)

        new_v1 = const * np.ones_like(v1)
        new_v2 = const * np.ones_like(v2)

        new_v1[nonzero_vpadding[kshift]] = v1[nonzero_vpadding[kshift]]

        for ki in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[kshift, ka, ki]
                idx = np.ix_(
                    [ki],
                    [ka],
                    nonzero_opadding[ki],
                    nonzero_vpadding[ka],
                    nonzero_vpadding[kb])
                new_v2[idx] = v2[idx]

        return (new_v1, new_v2)

    def ea_contract_r_vvvv(self, r2, vvvv, ka, kb, kc):
        r"""Contract one EA doubles block with a virtual-particle ladder.

        For the selected momenta, evaluate
        :math:`s_i^{ab}=\sum_{cd} V_{ab,cd}^* r_i^{cd}`, where V is the
        stored particle-particle integral block. Reconstruct virtual
        slices from DF factors when those are supplied instead.

        Args:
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
            ``solver.ea_contract_r_vvvv(r2, eris.Lvv, 0, 0, 0)``.
        """
        nocc = r2.shape[0]
        nvir = r2.shape[1]
        nkpts = self.nkpts
        kconserv = self.khelper.kconserv

        kd = kconserv[ka, kc, kb]
        r2 = np.ascontiguousarray(r2.reshape(nocc, -1))
        r2_vvvv = np.empty(
            (nvir, nvir, nocc), dtype=np.result_type(r2, self.mo_coeff[0]))
        chunk_size = self.chunk_size
        chunk_size = min(chunk_size, nvir)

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
            >>> from pyscf.pbc.adc import kadc_rhf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEA
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcea = kadc_rhf.KRADCEA(kmf).run(0)
            >>> mykradcea.get_trans_moments_orbital(0, 0).shape
            (5,)
        """
        self.method = check_implemented(self.method)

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
    make_rdm1_eigenvectors_slow = kadc_ea_rdm.make_rdm1_eigenvectors_slow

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

    _mask_frozen = mask_frozen_ea
