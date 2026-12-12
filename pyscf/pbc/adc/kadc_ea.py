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
from pyscf.pbc import tools
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_base import _KRADCCharged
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

    def renormalize_eigenvectors(self, kshift, U, nroots=None):
        r"""Normalize charged eigenvectors in the spin-adapted ADC metric.

        The metric is :math:`U_1^\dagger U_1+2U_2^\dagger U_2
        -U_2^\dagger P U_2`, where P exchanges the two
        particles, including their orbital and k indices.

        Args:
            kshift (int): Momentum sector fixing the exchange partner.
            U (ndarray): Writable floating or complex eigenvectors of shape
                (vector_size(), nroots). Columns must have nonzero metric norm.
                This routine scales U in place.
            nroots (int): Number of roots; must match the column count.

        Returns:
            ndarray: Normalized columns reshaped to (vector_size(), nroots).
            The result shares the mutated input data.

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
            >>> vectors = np.zeros((mykradcea.vector_size(), 1), dtype=complex)
            >>> vectors[0, 0] = 2
            >>> normalized = mykradcea.renormalize_eigenvectors(0, vectors, 1)
            >>> float(abs(normalized[0, 0]))
            1.0
        """
        if nroots is None:
            nroots = self.nroots
        nkpts = self.nkpts
        nocc = self.t2[0].shape[3]
        nvir = self.nvir
        n_singles = nvir

        # Use the spin-adapted doubles norm, including particle exchange.
        for I in range(U.shape[1]):
            U1 = U[:n_singles, I]
            U2 = U[n_singles:, I].reshape(nkpts, nkpts, nocc, nvir, nvir)
            UdotU = np.dot(U1.conj().ravel(), U1.ravel())
            for ka in range(nkpts):
                for kb in range(nkpts):
                    ki = self.khelper.kconserv[kb, kshift, ka]
                    UdotU += 2.0 * np.dot(
                        U2[ki, ka].conj().ravel(), U2[ki, ka].ravel()
                    ) - np.dot(
                        U2[ki, ka].conj().ravel(),
                        U2[ki, kb].transpose(0, 2, 1).ravel())
            U[:, I] /= np.sqrt(UdotU)

        U = U.reshape(-1, nroots)

        return U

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
                        t2_1_mla, eris_ovov[kl, kb, km])
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'mlad,ldmb->ab',
                        t2_1_mla, eris_ovov[kl, kd, km])

                    t2_1_lma = self.t2[0][kl, km, ka]
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'lmad,lbmd->ab',
                        t2_1_lma, eris_ovov[kl, kb, km])
                    M_ab[ka] -= 0.5 * einsum(
                        'lmad,lbmd->ab',
                        t2_1_lma, eris_ovov[kl, kb, km])
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'lmad,ldmb->ab',
                        t2_1_lma, eris_ovov[kl, kd, km])
                    del t2_1_lma

                    t2_1_lmb = self.t2[0][kl, km, kb]
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'lmbd,lamd->ab',
                        t2_1_lmb.conj(), eris_ovov[kl, ka, km].conj())
                    M_ab[ka] -= 0.5 * einsum(
                        'lmbd,lamd->ab',
                        t2_1_lmb.conj(), eris_ovov[kl, ka, km].conj())
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'lmbd,ldma->ab',
                        t2_1_lmb.conj(), eris_ovov[kl, kd, km].conj())
                    del t2_1_lmb

                    t2_1_mlb = self.t2[0][km, kl, kb]
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'mlbd,lamd->ab',
                        t2_1_mlb.conj(), eris_ovov[kl, ka, km].conj())
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'mlbd,ldma->ab',
                        t2_1_mlb.conj(), eris_ovov[kl, kd, km].conj())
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
                            t1_2[kl][a:a + k], eris_ovvv)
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
                            t1_2[kl][a:a + k].conj(), eris_ovvv.conj())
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
                            t1_2[kl][a:a + k], eris_ovvv)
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
                            t1_2[kl, a:a + k].conj(), eris_ovvv.conj())
                        del eris_ovvv
                        a += k

                else:
                    eris_ovvv = eris.ovvv
                    kd = kconserv[ka, kb, kl]
                    M_ab[ka] += 2. * einsum(
                        'ld,ldab->ab',
                        t1_2[kl], eris_ovvv[kl, kd, ka])
                    M_ab[ka] -= einsum(
                        'ld,lbad->ab',
                        t1_2[kl], eris_ovvv[kl, kb, ka])
                    kd = kconserv[kb, ka, kl]
                    M_ab[ka] += 2.0 * einsum(
                        'ld,ldba->ab',
                        t1_2[kl].conj(), eris_ovvv[kl, kd, kb].conj())
                    M_ab[ka] -= einsum(
                        'ld,labd->ab',
                        t1_2[kl].conj(), eris_ovvv[kl, ka, kb].conj())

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
                        t2_2_lma, eris_ovov[kl, kb, km])
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'lmad,ldmb->ab',
                        t2_2_lma, eris_ovov[kl, kd, km])
                    M_ab[ka] -= 0.5 * einsum(
                        'lmad,lbmd->ab',
                        t2_2_lma, eris_ovov[kl, kb, km])

                    t2_2_mla = self.t2[1][km, kl, ka]
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'mlad,lbmd->ab',
                        t2_2_mla, eris_ovov[kl, kb, km])
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'mlad,ldmb->ab',
                        t2_2_mla, eris_ovov[kl, kd, km])

                    t2_2_lmb = self.t2[1][kl, km, kb]
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'lmbd,lamd->ab',
                        t2_2_lmb.conj(), eris_ovov[kl, ka, km].conj())
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'lmbd,ldma->ab',
                        t2_2_lmb.conj(), eris_ovov[kl, kd, km].conj())
                    M_ab[ka] -= 0.5 * einsum(
                        'lmbd,lamd->ab',
                        t2_2_lmb.conj(), eris_ovov[kl, ka, km].conj())

                    t2_2_mlb = self.t2[1][km, kl, kb]
                    M_ab[ka] += 0.5 * 0.5 * einsum(
                        'mlbd,mdla->ab',
                        t2_2_mlb.conj(), eris_ovov[km, kd, kl].conj())
                    M_ab[ka] -= 0.5 * 0.5 * einsum(
                        'mlbd,ldma->ab',
                        t2_2_mlb.conj(), eris_ovov[kl, kd, km].conj())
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
                    temp_t2_v_1, eris_oovv[kn, km, ka])
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nemb,neam->ab',
                    temp_t2_v_1, eris_ovvo[kn, ke, ka])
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
                    temp_t2_v_1, eris_oovv[kn, km, ka])
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'mbne,neam->ab',
                    temp_t2_v_1, eris_ovvo[kn, ke, ka])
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
                    temp_t2_v_2, eris_oovv[kn, km, ka])
                M_ab[ka] -= 0.5 * 4.0 * einsum(
                    'nemb,neam->ab',
                    temp_t2_v_2, eris_ovvo[kn, ke, ka])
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
                    temp_t2_v_3, eris_ovvo[kn, ke, ka])
                M_ab[ka] += 0.5 * 2.0 * einsum(
                    'nemb,nmae->ab',
                    temp_t2_v_3, eris_oovv[kn, km, ka])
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
                    temp_t2_v_8, eris_oovv[kn, km, ka])
                M_ab[ka] -= einsum(
                    'mn,nbam->ab',
                    temp_t2_v_8, eris_ovvo[kn, kb, ka])
                del temp_t2_v_8

                temp_t2_v_9 = einsum(
                    'nled,mled->mn',
                    t2_1[kn, kl, ke], t2_1[km, kl, ke].conj())
                M_ab[ka] -= 4. * einsum(
                    'mn,nmab->ab',
                    temp_t2_v_9, eris_oovv[kn, km, ka])
                M_ab[ka] += 2. * einsum(
                    'mn,nbam->ab',
                    temp_t2_v_9, eris_ovvo[kn, kb, ka])
                del temp_t2_v_9

            log.timer_debug1('start:Mab vvvv||O(No^2*Nv^3*Nk^3)')
            # Reuse the particle-particle ladder from the amplitude
            # calculation.
            for km in range(nkpts):
                for kl in range(nkpts):
                    kf = kconserv[km, kl, ka]
                    temp_t2 = self.imds.t2_1_vvvv[:]
                    t2_1_mla = self.t2[0][km, kl, ka]
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'mlaf,mlbf->ab',
                        t2_1_mla, temp_t2[km, kl, kb].conj())
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'mlaf,lmbf->ab',
                        t2_1_mla, temp_t2[kl, km, kb].conj())
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'mlaf,mlfb->ab',
                        t2_1_mla, temp_t2[km, kl, kf].conj())
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'mlaf,lmfb->ab',
                        t2_1_mla, temp_t2[kl, km, kf].conj())
                    M_ab[ka] -= 0.5 * einsum(
                        'mlaf,mlbf->ab',
                        t2_1_mla, temp_t2[km, kl, kb].conj())
                    del t2_1_mla

                    t2_1_lma = self.t2[0][kl, km, ka]
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'lmaf,mlbf->ab',
                        t2_1_lma, temp_t2[km, kl, kb].conj())
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'lmaf,lmbf->ab',
                        t2_1_lma, temp_t2[kl, km, kb].conj())
                    M_ab[ka] -= 0.5 * 0.25 * einsum(
                        'lmaf,mlfb->ab',
                        t2_1_lma, temp_t2[km, kl, kf].conj())
                    M_ab[ka] += 0.5 * 0.25 * einsum(
                        'lmaf,lmfb->ab',
                        t2_1_lma, temp_t2[kl, km, kf].conj())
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
                        if eris.vvvv is None:
                            chunk_size = (self.chunk_size)
                            chunk_size = min(chunk_size, nvir)
                            a = 0
                            for p in range(0, nvir, chunk_size):
                                eris_vvvv = _ChemistsERIs.vvvv_df(
                                    eris.Lvv[kb, ka],
                                    eris.Lvv[ke, kf],
                                    p,
                                    chunk_size) / nkpts
                                k = eris_vvvv.shape[0]
                                M_ab[ka, a:a + k] -= einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_1, eris_vvvv)
                                M_ab[ka, a:a + k] += einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_2, eris_vvvv)
                                M_ab[ka, a:a + k] += einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_3, eris_vvvv)
                                M_ab[ka, a:a + k] -= einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_4, eris_vvvv)
                                M_ab[ka, a:a + k] += 2. * einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_5, eris_vvvv)
                                del eris_vvvv

                                eris_vvvv = _ChemistsERIs.vvvv_df(
                                    eris.Lvv[kb, kf],
                                    eris.Lvv[ke, ka],
                                    p,
                                    chunk_size) / nkpts
                                M_ab[ka, a:a + k] += 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_1, eris_vvvv)
                                M_ab[ka, a:a + k] -= 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_2, eris_vvvv)
                                M_ab[ka, a:a + k] -= 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_3, eris_vvvv)
                                M_ab[ka, a:a + k] += 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_4, eris_vvvv)
                                M_ab[ka, a:a + k] -= einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_5, eris_vvvv)
                                del eris_vvvv
                                a += k

                        elif isinstance(eris.vvvv, np.ndarray):
                            eris_vvvv = eris.vvvv
                            M_ab[ka] -= einsum(
                                'ef,aebf->ab',
                                temp_t2_vv_1, eris_vvvv[ka, ke, kb])
                            M_ab[ka] += einsum(
                                'ef,aebf->ab',
                                temp_t2_vv_2, eris_vvvv[ka, ke, kb])
                            M_ab[ka] += einsum(
                                'ef,aebf->ab',
                                temp_t2_vv_3, eris_vvvv[ka, ke, kb])
                            M_ab[ka] -= einsum(
                                'ef,aebf->ab',
                                temp_t2_vv_4, eris_vvvv[ka, ke, kb])
                            M_ab[ka] += 2.0 * einsum(
                                'ef,aebf->ab',
                                temp_t2_vv_5, eris_vvvv[ka, ke, kb])
                            M_ab[ka] += 0.5 * einsum(
                                'ef,aefb->ab',
                                temp_t2_vv_1, eris_vvvv[ka, ke, kf])
                            M_ab[ka] -= 0.5 * einsum(
                                'ef,aefb->ab',
                                temp_t2_vv_2, eris_vvvv[ka, ke, kf])
                            M_ab[ka] -= 0.5 * einsum(
                                'ef,aefb->ab',
                                temp_t2_vv_3, eris_vvvv[ka, ke, kf])
                            M_ab[ka] += 0.5 * einsum(
                                'ef,aefb->ab',
                                temp_t2_vv_4, eris_vvvv[ka, ke, kf])
                            M_ab[ka] -= einsum(
                                'ef,aefb->ab',
                                temp_t2_vv_5, eris_vvvv[ka, ke, kf])
                        else:
                            chunk_size = (self.chunk_size)
                            chunk_size = min(chunk_size, nvir)
                            a = 0
                            for p in range(0, nvir, chunk_size):
                                eris_vvvv = eris.vvvv[kb, ke, ka,
                                    p:p + chunk_size]
                                k = eris_vvvv.shape[0]
                                M_ab[ka, a:a + k] -= einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_1, eris_vvvv)
                                M_ab[ka, a:a + k] += einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_2, eris_vvvv)
                                M_ab[ka, a:a + k] += einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_3, eris_vvvv)
                                M_ab[ka, a:a + k] -= einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_4, eris_vvvv)
                                M_ab[ka, a:a + k] += 2. * einsum(
                                    'ef,aebf->ab',
                                    temp_t2_vv_5, eris_vvvv)
                                del eris_vvvv
                                eris_vvvv = eris.vvvv[ka, ke, kf,
                                    p:p + chunk_size]
                                M_ab[ka, a:a + k] += 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_1, eris_vvvv)
                                M_ab[ka, a:a + k] -= 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_2, eris_vvvv)
                                M_ab[ka, a:a + k] -= 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_3, eris_vvvv)
                                M_ab[ka, a:a + k] += 0.5 * einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_4, eris_vvvv)
                                M_ab[ka, a:a + k] -= einsum(
                                    'ef,aefb->ab',
                                    temp_t2_vv_5, eris_vvvv)
                                del eris_vvvv
                                a += k
                        del temp_t2_vv_1
                        del temp_t2_vv_2
                        del temp_t2_vv_3
                        del temp_t2_vv_4
                        del temp_t2_vv_5
        return M_ab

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
        log = logger.Logger(self.stdout, self.verbose)
        self.method = check_implemented(self.method)
        if M_ab is None:
            M_ab = self.get_imds(eris=eris)

        e_occ, e_vir = self.e_occ, self.e_vir
        diagonal = np.empty(self.vector_size(),
                            dtype=np.result_type(M_ab, e_occ, e_vir))
        # These views follow the same C-order layout as the matrix action.
        singles = diagonal[:self.n_singles]
        doubles = diagonal[self.n_singles:].reshape(self.doubles_shape)
        singles[:] = np.diagonal(M_ab[kshift])
        kconserv = self.khelper.kconserv
        momenta = np.arange(self.nkpts)
        # Stream one occupied-k slab and broadcast both virtual orbitals;
        # the second particle momentum is fixed by conservation.
        for ki in range(self.nkpts):
            kb = kconserv[kshift, momenta, ki]
            doubles[ki] = (
                e_vir[:, None, :, None] + e_vir[kb][:, None, None, :])
            doubles[ki] -= e_occ[ki][None, :, None, None]

        if self.frozen is not None or any(
                coeff.shape[1] != self.nmo for coeff in self.mo_coeff):
            singles[:], doubles[:] = self.mask_frozen_ea(
                singles, doubles, kshift, const=LARGE_DENOM)
        log.timer_debug1('Completed ea_diag calculation')
        return diagonal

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
        self.method = method = check_implemented(self.method)
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        kconserv = self.khelper.kconserv
        n_singles = self.n_singles
        e_occ, e_vir = self.e_occ, self.e_vir
        madelung = None
        if method in ('adc(2)-x', 'adc(3)') and self.exxdiv is not None:
            madelung = tools.madelung(self.cell, self.kpts)

        if M_ab is None:
            M_ab = self.get_imds(eris=eris)

        # Calculate sigma vector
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

            r1 = r[:n_singles]
            r2 = r[n_singles:].reshape(nkpts, nkpts, nocc, nvir, nvir)
            # Accumulate the doubles directly into the outgoing sigma vector.
            sigma = np.zeros(r.size, dtype=np.result_type(M_ab, r, complex))
            s1 = sigma[:n_singles]
            np.matmul(M_ab[kshift], r1, out=s1)
            s2 = sigma[n_singles:].reshape(r2.shape)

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
                                eris_ovvv = eris.ovvv[:]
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
                                eris_ovvv = eris.ovvv[:]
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
                                        eris_ovvv, r1)
                                    temp_2_1[a:a + k] += einsum(
                                        'ldxb,b->lxd',
                                        eris_ovvv, r1)
                                    del eris_ovvv

                                    eris_ovvv = _ChemistsERIs.ovvv_df(
                                        eris.Lov[kl, kb],
                                        eris.Lvv[kx, kd],
                                        p,
                                        chunk_size).reshape(
                                        -1, nvir, nvir, nvir) / nkpts
                                    temp_1_1[a:a + k] -= einsum(
                                        'lbxd,b->lxd',
                                        eris_ovvv, r1)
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
                                        eris_ovvv, r1)
                                    del eris_ovvv
                                    a += k
                            else:
                                kd = kconserv[ki, ky, kl]
                                kb = kconserv[kl, kd, kx]
                                eris_ovvv = eris.ovvv[:]
                                temp_1_1 += einsum(
                                    'ldxb,b->lxd',
                                    eris_ovvv[kl, kd, kx], r1)
                                temp_1_1 -= einsum(
                                    'lbxd,b->lxd',
                                    eris_ovvv[kl, kb, kx], r1)
                                temp_2_1 += einsum(
                                    'ldxb,b->lxd',
                                    eris_ovvv[kl, kd, kx], r1)

                                kd = kconserv[kl, kshift, ky]
                                kb = kconserv[ky, kd, kl]
                                temp -= einsum(
                                    'lbyd,b->lyd',
                                    eris_ovvv[kl, kb, ky], r1)
                                del eris_ovvv

                            kd = kconserv[kl, ky, ki]
                            s2[ki, kx] += einsum(
                                'lxd,lidy->ixy',
                                temp_1_1.conj(), t2_1[kl, ki, kd].conj())
                            s2[ki, kx] += einsum(
                                'lxd,ilyd->ixy',
                                temp_2_1.conj(), t2_1[ki, kl, ky].conj())
                            s2[ki, kx] -= einsum(
                                'lxd,ildy->ixy',
                                temp_2_1.conj(), t2_1[ki, kl, kd].conj())

                            kd = kconserv[kl, kx, ki]
                            s2[ki, kx] += einsum(
                                'lyd,lixd->ixy',
                                temp.conj(), t2_1[kl, ki, kx].conj())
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
                    T2[kj, ka] -= t2_1_t[:, orb, :, :].conj()

        else:

            T1 += idn_vir[(orb - nocc), :]
            for kk in range(nkpts):
                for kc in range(nkpts):
                    kl = self.khelper.kconserv[kc, kk, kshift]
                    ka = self.khelper.kconserv[kc, kl, kk]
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

                        t2_2_t = t2_2[ki, kj, ka].conj().transpose(1, 0, 2, 3)

                        T2[kj, ka] -= t2_2_t[:, orb, :, :].conj()

        # Dress the one-particle transition at third order.
        if (method == 'adc(3)'):
            if orb < nocc:
                for kk in range(nkpts):
                    for kc in range(nkpts):
                        ka = self.khelper.kconserv[kk, kc, kshift]
                        T1 += 0.5 * einsum(
                            'kac,ck->a',
                            t2_1[kk, kshift, kc][:, orb, :, :], t1_2[kc].T)
                        T1 -= 0.5 * einsum(
                            'kac,ck->a',
                            t2_1[kshift, kk, ka][orb, :, :, :], t1_2[kc].T)
                        T1 -= 0.5 * einsum(
                            'kac,ck->a',
                            t2_1[kshift, kk, ka][orb, :, :, :], t1_2[kc].T)

            else:
                for kk in range(nkpts):
                    for kc in range(nkpts):
                        kl = self.khelper.kconserv[kk, kc, kshift]
                        ka = self.khelper.kconserv[kl, kc, kk]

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

        # Combine direct and particle-exchanged doubles before flattening.
        for ka in range(nkpts):
            for kb in range(nkpts):
                ki = self.khelper.kconserv[kb, kshift, ka]
                T2[ki, ka] += T2[ki, ka] - T2[ki, kb].transpose(0, 2, 1)

        T2 = T2.reshape(-1)
        T = np.hstack((T1, T2))

        return T

    def make_rdm1_eigenvectors_slow(self, L, R, kshift):
        r"""Evaluate the retained explicit-loop charged density expression.

        This reference path exposes the orbital and momentum contractions used
        for the active-space density. Production root calculations use the
        blocked make_rdm1_eigenvectors() implementation instead.

        Args:
            L, R (array_like): Left and right state vectors of length
                vector_size(). L is conjugated internally; supply the original
                ket coefficients, not an already conjugated bra.
            kshift (int): Charged momentum sector.

        Returns:
            ndarray: Complex active MO density of shape (nkpts, nmo, nmo).
            Ground amplitudes must already be present; inputs are copied.
            This legacy path has no additional if_ss reference-density flag.

        Examples:
            For a normalized sector-zero vector ``u``, compute its density
            with ``solver.make_rdm1_eigenvectors_slow(u, u, 0)``.
        """
        L = np.array(L).ravel().conj()
        R = np.array(R).ravel()

        t2_ov = self.t1[0]
        t1_oovv = self.t2[0]

        kconserv = self.khelper.kconserv

        nocc = self.nocc
        nmo = self.nmo
        nvir = nmo - nocc
        nkpts = self.nkpts

        n_singles = nvir
        n_doubles = nkpts * nkpts * nocc * nvir * nvir

        s1 = 0
        f1 = n_singles
        s2 = f1
        f2 = s2 + n_doubles

        rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
        kd_oc = np.identity(nocc)

        L1 = L[s1:f1]
        L2 = L[s2:f2]
        R1 = R[s1:f1]
        R2 = R[s2:f2]

        L2 = L2.reshape(nkpts, nkpts, nocc, nvir, nvir)
        R2 = R2.reshape(nkpts, nkpts, nocc, nvir, nvir)

        # Occupied-occupied density block.
        # 000
        for ki in range(nkpts):
            rdm1[ki][:nocc, :nocc] += 2 * einsum('ij,m,m->ij', kd_oc, L1, R1)
        # 101
        for ka in range(nkpts):
            for ki in range(nkpts):
                kb = kconserv[ki, ka, kshift]
                rdm1[ki][:nocc, :nocc] -= 2 * einsum(
                    'Jab,Iab->IJ',
                    L2[ki][ka], R2[ki][ka])
                rdm1[ki][:nocc, :nocc] += einsum(
                    'Jab,Iba->IJ',
                    L2[ki][ka], R2[ki][kb])
        for kj in range(nkpts):
            for ki in range(nkpts):
                for ka in range(nkpts):
                    kb = kconserv[ki, ka, kshift]
                    rdm1[kj][:nocc, :nocc] += 4 * einsum(
                        'iab,iab,IJ->IJ',
                        L2[ki][ka], R2[ki][ka], kd_oc)
                    rdm1[kj][:nocc, :nocc] -= 2 * einsum(
                        'iab,iba,IJ->IJ',
                        L2[ki][ka], R2[ki][kb], kd_oc)
        # 020
        for kj in range(nkpts):
            for ki in range(nkpts):
                for kb in range(nkpts):
                    kc = kconserv[kj, kb, ki]
                    rdm1[kj][:nocc, :nocc] -= 4 * einsum(
                        'a,a,Iibc,Jibc->IJ',
                        L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kb].conj()
                    )
                    rdm1[kj][:nocc, :nocc] += 2 * einsum(
                        'a,a,Iibc,Jicb->IJ',
                        L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kc].conj()
                    )
                kb = kshift
                kc = kconserv[kj, kb, ki]
                rdm1[kj][:nocc, :nocc] += 2 * einsum(
                    'a,b,Iiac,Jibc->IJ',
                    L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kb].conj())
                rdm1[kj][:nocc, :nocc] -= einsum(
                    'a,b,Iiac,Jicb->IJ',
                    L1, R1, t1_oovv[kj][ki][kb], t1_oovv[kj][ki][kc].conj())
                rdm1[kj][:nocc, :nocc] -= einsum(
                    'a,b,Iica,Jibc->IJ',
                    L1, R1, t1_oovv[kj][ki][kc], t1_oovv[kj][ki][kb].conj())
                rdm1[kj][:nocc, :nocc] += 2 * einsum(
                    'a,b,Iica,Jicb->IJ',
                    L1, R1, t1_oovv[kj][ki][kc], t1_oovv[kj][ki][kc].conj())

        # Virtual-virtual density block.
        # 000
        rdm1[kshift][nocc:, nocc:] += einsum('A,B->AB', L1, R1)
        # 101
        for ka in range(nkpts):
            for ki in range(nkpts):
                kb = kconserv[ki, ka, kshift]
                rdm1[kb][nocc:, nocc:] += 2 * einsum(
                    'iAa,iBa->AB',
                    L2[ki][kb], R2[ki][kb])
                rdm1[kb][nocc:, nocc:] -= einsum(
                    'iAa,iaB->AB',
                    L2[ki][kb], R2[ki][ka])
                rdm1[kb][nocc:, nocc:] -= einsum(
                    'iaA,iBa->AB',
                    L2[ki][ka], R2[ki][kb])
                rdm1[kb][nocc:, nocc:] += 2 * einsum(
                    'iaA,iaB->AB',
                    L2[ki][ka], R2[ki][ka])
        # 020
        for ki in range(nkpts):
            for kj in range(nkpts):
                ka = kshift
                kb = kconserv[ki, ka, kj]
                rdm1[ka][nocc:, nocc:] -= einsum(
                    'A,a,ijBb,ijab->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
                rdm1[ka][nocc:, nocc:] += 1 / 2 * einsum(
                    'A,a,ijBb,ijba->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())
                rdm1[ka][nocc:, nocc:] -= einsum(
                    'a,B,ijab,ijAb->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
                rdm1[ka][nocc:, nocc:] += 1 / 2 * einsum(
                    'a,B,ijab,ijbA->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())
                for ka in range(nkpts):
                    kb = kconserv[ki, ka, kj]
                    rdm1[ka][nocc:, nocc:] += 4 * einsum(
                        'a,a,ijBb,ijAb->AB',
                        L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj()
                    )
                    rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                        'a,a,ijBb,ijbA->AB',
                        L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj()
                    )
                kb = kshift
                ka = kconserv[ki, kb, kj]
                rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                    'a,b,ijBa,ijAb->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
                rdm1[ka][nocc:, nocc:] += einsum(
                    'a,b,ijBa,ijbA->AB',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())

        # Occupied-virtual density block.
        # 100
        for ki in range(nkpts):
            rdm1[ki][:nocc, nocc:] -= einsum('a,IAa->IA', L1, R2[ki][ki])
            ka = kshift
            rdm1[ki][:nocc, nocc:] += 2 * einsum('a,IaA->IA', L1, R2[ki][ka])
        # 110
        for ki in range(nkpts):
            for ka in range(nkpts):
                kj = kshift
                kb = kconserv[ki, ka, kj]
                rdm1[kj][:nocc, nocc:] -= 2 * einsum(
                    'iab,A,Iiab->IA',
                    L2[ki][ka], R1, t1_oovv[kj][ki][ka])
                rdm1[kj][:nocc, nocc:] += einsum(
                    'iab,A,Iiba->IA',
                    L2[ki][ka], R1, t1_oovv[kj][ki][kb])
            for kj in range(nkpts):
                ka = kshift
                kb = kconserv[kj, kj, ki]
                rdm1[kj][:nocc, nocc:] += 4 * einsum(
                    'iab,a,IiAb->IA',
                    L2[ki][ka], R1, t1_oovv[kj][ki][kj])
                rdm1[kj][:nocc, nocc:] -= 2 * einsum(
                    'iab,a,IibA->IA',
                    L2[ki][ka], R1, t1_oovv[kj][ki][kb])
                rdm1[kj][:nocc, nocc:] -= 2 * einsum(
                    'iab,b,IiAa->IA',
                    L2[ki][ka], R1, t1_oovv[kj][ki][kj])
                rdm1[kj][:nocc, nocc:] += einsum(
                    'iab,b,IiaA->IA',
                    L2[ki][ka], R1, t1_oovv[kj][ki][ka])

        # Virtual-occupied density block.
        for ki in range(nkpts):
            rdm1[ki][nocc:, :nocc] = rdm1[ki][:nocc, nocc:].conj().T

        if self.approx_trans_moments is False or self.method == "adc(3)":
            ki = kshift
            # Occupied-virtual density block.
            rdm1[ki][:nocc, nocc:] -= einsum('a,A,Ia->IA', L1, R1, t2_ov[ki])
            for kj in range(nkpts):
                rdm1[kj][:nocc, nocc:] += 2 * einsum(
                    'a,a,IA->IA',
                    L1, R1, t2_ov[kj])
                # Virtual-occupied density block.
                rdm1[kj][nocc:, :nocc] = rdm1[kj][:nocc, nocc:].conj().T

        return rdm1

    def make_rdm1_eigenvectors(self, L, R, kshift, if_ss):
        r"""Contract left/right charged vectors into an active MO density.

        The blocked contractions retain three independent ground-amplitude
        k axes and the sector-conserving doubles layout. Occupied-virtual
        ground-state terms follow approx_trans_moments and the ADC order.

        Args:
            L, R (array_like): Metric-normalized state vectors of length
                vector_size(). Each is copied; L is conjugated internally.
                For an ordinary state density, pass the same ket vector twice.
            kshift (int): Charged momentum sector.
            if_ss (bool): Add the reference-density contribution used in
                state-specific FNO generation; False gives the charged density.

        Returns:
            ndarray: Complex active MO density of shape (nkpts, nmo, nmo).
            The routine neither restores frozen orbitals nor transforms to AOs.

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
            >>> excitation_results = mykradcea.kernel(1, kptlist=[0])
            >>> ket = mykradcea.renormalize_eigenvectors(
            ...     0, mykradcea.U[0].T.copy(), 1)
            >>> density = mykradcea.make_rdm1_eigenvectors(
            ...     ket[:, 0], ket[:, 0], 0, False)
            >>> density.shape
            (2, 2, 2)
        """
        L = np.array(L).ravel().conj()
        R = np.array(R).ravel()

        t2_ov = self.t1[0]
        t1_oovv = self.t2[0]

        kconserv = self.khelper.kconserv
        kconserv_s = kconserv[kshift, :, :]

        nocc = self.nocc
        nmo = self.nmo
        nvir = nmo - nocc
        nkpts = self.nkpts
        occ_list = range(nocc)

        # Gather the exchanged virtual momenta of the ground-state doubles.
        t1_oovv_sjb = np.zeros_like(t1_oovv[0])
        t1_oovv_sja = t1_oovv[kshift]
        t1_oovv_ijs = t1_oovv[:, :, kshift, :, :, :]

        kj, ka = np.indices((nkpts, nkpts))
        kb = self.khelper.kconserv[kshift, ka, kj]
        t1_oovv_sjb[kj, ka] = t1_oovv_sja[kj, kb]

        n_singles = nvir
        n_doubles = nkpts * nkpts * nocc * nvir * nvir

        s1 = 0
        f1 = n_singles
        s2 = f1
        f2 = s2 + n_doubles

        rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)

        L1 = L[s1:f1]
        L2 = L[s2:f2]
        R1 = R[s1:f1]
        R2 = R[s2:f2]

        L2 = L2.reshape(nkpts, nkpts, nocc, nvir, nvir)
        R2 = R2.reshape(nkpts, nkpts, nocc, nvir, nvir)
        R2_iba = np.zeros_like(R2)
        L2_iba = np.zeros_like(L2)

        # Align exchanged particle pairs in the EA vectors.
        ka, ki = np.indices((nkpts, nkpts))
        kb = kconserv_s[ka, ki]
        R2_iba[ki, ka] = R2[ki, kb]
        L2_iba[ki, ka] = L2[ki, kb]
        R2_isb = R2[:, kshift, :, :, :]
        L2_isb = L2[:, kshift, :, :, :]
        # Occupied-occupied density block.
        # 000
        rdm1[:, occ_list, occ_list] += 2 * einsum('m,m->', L1, R1)
        # 101
        rdm1[:, :nocc, :nocc] -= 2 * einsum('KkJab,KkIab->KIJ', L2, R2)
        rdm1[:, :nocc, :nocc] += einsum('KkJab,KkIba->KIJ', L2, R2_iba)
        rdm1[:, occ_list, occ_list] += 4 * einsum('Kkiab,Kkiab->', L2, R2)
        rdm1[:, occ_list, occ_list] -= 2 * einsum('Kkiab,Kkiba->', L2, R2_iba)
        # 020
        rdm1[:, :nocc, :nocc] += 2 * einsum(
            'a,b,KkIiac,KkJibc->KIJ',
            L1, R1, t1_oovv_ijs, t1_oovv_ijs.conj())

        # Virtual-virtual density block.
        # 000
        rdm1[kshift, nocc:, nocc:] += einsum('A,B->AB', L1, R1)
        # 101
        rdm1[:, nocc:, nocc:] += 2 * einsum('kKiAa,kKiBa->KAB', L2, R2)
        rdm1[:, nocc:, nocc:] -= einsum('kKiAa,kKiaB->KAB', L2, R2_iba)
        rdm1[:, nocc:, nocc:] -= einsum('kKiaA,kKiBa->KAB', L2_iba, R2)
        rdm1[:, nocc:, nocc:] += 2 * einsum('kKiaA,kKiaB->KAB', L2_iba, R2_iba)
        # 020
        rdm1[kshift, nocc:, nocc:] -= einsum(
            'A,a,kKijBb,kKijab->AB',
            L1, R1, t1_oovv_ijs, t1_oovv_ijs.conj())
        rdm1[kshift, nocc:, nocc:] -= einsum(
            'a,B,kKijab,kKijAb->AB',
            L1, R1, t1_oovv_ijs, t1_oovv_ijs.conj())

        # Occupied-virtual density block.
        # 100
        rdm1[:, :nocc, nocc:] -= einsum('a,KKIAa->KIA', L1, R2)
        rdm1[:, :nocc, nocc:] += 2 * einsum('a,KIaA->KIA', L1, R2_isb)
        # 110
        rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
            'kKiab,A,kKIiab->IA',
            L2, R1, t1_oovv_sja)
        rdm1[kshift, :nocc, nocc:] += einsum(
            'kKiab,A,kKIiba->IA',
            L2, R1, t1_oovv_sjb)
        rdm1[:, :nocc, nocc:] += einsum(
            'kiab,b,KkIiaA->KIA',
            L2_isb, R1, t1_oovv_ijs)

        del (R2_iba)
        del (L2_iba)
        del (R2_isb)
        del (t1_oovv_sjb)
        del (t1_oovv_sja)

        kj, ka = np.indices((nkpts, nkpts))
        idx0 = np.arange(nkpts)[:, None]
        LR = np.dot(L1, R1)
        # Include the reference density when building a state-specific density.
        if if_ss:
            rdm1[:, :nocc, :nocc] += np.identity(nocc)
            LR += 1.
        t1_oovv_ijs_b = np.zeros_like(t1_oovv[0])
        oo = np.zeros((nkpts, nocc, nocc), dtype=np.complex128)
        vv = np.zeros((nkpts, nvir, nvir), dtype=np.complex128)
        ov = np.zeros((nkpts, nocc, nvir), dtype=np.complex128)
        for ki in range(nkpts):
            kb = self.khelper.kconserv[ki, ka, kj]
            t1_oovv_np = np.array(t1_oovv[ki])
            t1_oovv_ijb = t1_oovv_np[idx0, kb]
            t1_oovv_ijs_b[ki] = t1_oovv_ijb[:, kshift].copy()
            # Occupied-occupied density block.
            oo[ki] -= 4 * einsum(
                'KkIibc,KkJibc->IJ',
                t1_oovv_np, t1_oovv_np.conj())
            oo[ki] += 2 * einsum(
                'KkIibc,KkJicb->IJ',
                t1_oovv_np, t1_oovv_ijb.conj())
            # Virtual-virtual density block.
            vv += 4 * einsum(
                'kKijBb,kKijAb->KAB',
                t1_oovv_np, t1_oovv_np.conj())
            vv -= 2 * einsum(
                'kKijBb,kKijbA->KAB',
                t1_oovv_np, t1_oovv_ijb.conj())
            # Occupied-virtual density block.
            ov[ki] += 4 * einsum(
                'kiab,a,kIiAb->IA',
                L2_isb, R1, t1_oovv_np[:, ki])
            ov[ki] -= 2 * einsum('kiab,a,kkIibA->IA', L2_isb, R1, t1_oovv_np)
            ov[ki] -= 2 * einsum(
                'kiab,b,kIiAa->IA',
                L2_isb, R1, t1_oovv_np[:, ki])
            del (t1_oovv_ijb)
            del (t1_oovv_np)

        oo *= LR
        vv *= LR
        rdm1[:, :nocc, :nocc] += oo
        rdm1[:, nocc:, nocc:] += vv
        rdm1[:, :nocc, nocc:] += ov
        del (oo)
        del (vv)
        del (ov)
        del (L2_isb)

        ki, ka = np.indices((nkpts, nkpts))
        kj = kconserv_s[ki, ka]
        t1_oovv_ijas = t1_oovv_ijs_b[idx0, kj]
        t1_oovv_ijsa = t1_oovv_ijs[idx0, kj]
        # Occupied-occupied density block.
        rdm1[:, :nocc, :nocc] -= einsum(
            'a,b,KkIiac,KkJicb->KIJ',
            L1, R1, t1_oovv_ijs, t1_oovv_ijs_b.conj())
        rdm1[:, :nocc, :nocc] -= einsum(
            'a,b,KkIica,KkJibc->KIJ',
            L1, R1, t1_oovv_ijs_b, t1_oovv_ijs.conj())
        rdm1[:, :nocc, :nocc] += 2 * einsum(
            'a,b,KkIica,KkJicb->KIJ',
            L1, R1, t1_oovv_ijs_b, t1_oovv_ijs_b.conj())
        # Virtual-virtual density block.
        rdm1[kshift, nocc:, nocc:] += 1 / 2 * einsum(
            'A,a,kKijBb,kKijba->AB',
            L1, R1, t1_oovv_ijs, t1_oovv_ijs_b.conj())
        rdm1[kshift, nocc:, nocc:] += 1 / 2 * einsum(
            'a,B,kKijab,kKijbA->AB',
            L1, R1, t1_oovv_ijs, t1_oovv_ijs_b.conj())
        rdm1[:, nocc:, nocc:] -= 2 * einsum(
            'a,b,kKijBa,kKijAb->KAB',
            L1, R1, t1_oovv_ijas, t1_oovv_ijas.conj())
        rdm1[:, nocc:, nocc:] += einsum(
            'a,b,kKijBa,kKijbA->KAB',
            L1, R1, t1_oovv_ijas, t1_oovv_ijsa.conj())
        del (t1_oovv_ijas)
        del (t1_oovv_ijsa)
        del (t1_oovv_ijs)
        del (t1_oovv_ijs_b)

        # Virtual-occupied density block.
        rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)

        if self.approx_trans_moments is False or self.method == "adc(3)":
            rdm1[kshift, :nocc, nocc:] -= einsum(
                'a,A,Ia->IA',
                L1, R1, t2_ov[kshift])
            rdm1[:, :nocc, nocc:] += 2 * LR * t2_ov
            # Virtual-occupied density block.
            rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(
                0, 2, 1)

        return rdm1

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
