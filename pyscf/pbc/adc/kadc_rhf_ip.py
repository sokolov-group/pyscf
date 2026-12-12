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

"""Periodic restricted ADC for ionization."""
import time

import numpy as np

from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc.adc import kadc_ip_rdm
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_batch import gather
from pyscf.pbc.adc.kadc_charged import _KRADCCharged, charged_diagonal
from pyscf.pbc.adc.kadc_tensor import start_sigma
from pyscf.pbc.adc.lib import check_implemented, einsum
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import padding_k_idx


class KRADCIP(_KRADCCharged):
    r"""Solve restricted periodic ionization ADC in one-hole/particle sectors.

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

    Vectors concatenate a one-hole block of length nocc and a C-flattened
    two-hole/one-particle tensor of shape (nkpts, nkpts, nvir, nocc, nocc).
    Results follow kptlist order. Converted objects share an amplitude-storage
    owner; recomputing either object preserves the other object's reference
    arrays.

    The inherited run() method returns this object for chaining. Use run(0) to
    prepare only the reference, or run(nroots) for all sectors. Use kernel(...,
    kptlist=...) when selecting individual momentum sectors.

    Methods:
        renormalize_eigenvectors: Normalize charged eigenvectors in the spin-
            adapted ADC metric.
        get_diag: Construct the ionization Davidson diagonal.
        matvec: Return a callable applying the ionization effective
            Hamiltonian.
        mask_frozen_ip: Replace inactive padding in charged vector blocks by a
            constant.
        get_trans_moments_orbital: Build the effective ionization transition
            vector for one MO.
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
        >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcip = kadc_rhf.KRADCIP(kmf).run(0)
        >>> excitation_results = mykradcip.kernel(nroots=1, kptlist=[0])
        >>> energies = mykradcip.E
        >>> vectors = mykradcip.U
        >>> strengths = mykradcip.P
        >>> amplitudes = mykradcip.X
        >>> energies.round(6).tolist()
        [[0.371589]]
        >>> vectors.shape, amplitudes.shape
        ((1, 1, 5), (1, 2, 1))
    """

    # Supply the one-hole and two-hole/one-particle blocks to the driver.

    _pole_sign = -1

    def _get_adc0_ham(self):
        r"""Return the zeroth-order IP orbital-energy intermediate.

        The ADC effective Hamiltonian is conventionally denoted M; see
        doi:10.1063/1.5131771. M_ij is its zeroth-order singles intermediate;
        the physical IP singles block uses its negative.

        Returns:
            ndarray: Diagonal canonical occupied energies in Hartree, shape
            (nkpts, nocc, nocc). Frozen orbitals are excluded and padding
            follows e_occ. Higher-order corrections are supplied by the other
            _get_adc*_ham helpers.
        """
        M_ij = np.zeros(
            (self.nkpts, self.nocc, self.nocc),
            dtype=self.padded_coeff.dtype)
        # Set the diagonal to the canonical zeroth-order orbital energies.
        indices = np.arange(self.nocc)
        M_ij[:, indices, indices] = self.e_occ
        return M_ij

    # Matrix rows have the phase of an outgoing configuration. Conjugate
    # contractions written in the opposite (incoming) orbital order.
    def _get_adc2_ham(self, eris, M=None):
        r"""Add the second-order IP singles correction.

        This helper contributes to the 1h-1h singles block of the ADC effective
        Hamiltonian M; see doi:10.1063/1.5131771. The IP convention uses minus
        the accumulated M_ij intermediate.

        Args:
            eris (_ChemistsERIs): Open active-space integrals in chemist
                notation.
            M (ndarray, optional): Accumulation target, shape (nkpts, nocc,
                nocc). None allocates a zero correction.

        Returns:
            ndarray: The correction alone, or the updated input M. The physical
            singles block is minus this intermediate. Requires first-order t2.
            ADC(2)-x uses the same singles correction as ADC(2).
        """
        nkpts = self.nkpts
        kconserv = self.khelper.kconserv
        eris_ovov = eris.ovov
        t2_1 = self.t2[0]
        M_ij = np.zeros_like(self._get_adc0_ham()) if M is None else M
        # Accumulate the doubles contribution at fixed external hole momentum.
        for ki in range(nkpts):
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
        return M_ij

    def _get_adc3_ham(self, eris, M=None):
        r"""Add only the third-order IP singles correction.

        This helper contributes to the 1h-1h singles block of the ADC effective
        Hamiltonian M; see doi:10.1063/1.5131771. The IP convention uses minus
        the accumulated M_ij intermediate.

        Args:
            eris (_ChemistsERIs): Open integrals including the required
                occupied/virtual blocks or their density-fitting factors.
            M (ndarray, optional): Accumulation target, shape (nkpts, nocc,
                nocc). None allocates a zero correction.

        Returns:
            ndarray: The correction alone, or M updated in place. Requires
            ADC(3) reference amplitudes and intermediates. Lower orders are
            supplied separately by _get_adc0_ham() and _get_adc2_ham(). The
            physical singles block is minus this intermediate.
        """
        nkpts = self.nkpts
        kconserv = self.khelper.kconserv
        eris_ovov = eris.ovov
        M_ij = np.zeros_like(self._get_adc0_ham()) if M is None else M
        t1_2 = self.t1[0]
        eris_ovoo = eris.ovoo
        eris_ovvo = eris.ovvo
        eris_oovv = eris.oovv
        eris_oooo = eris.oooo

        # Dress the hole block with second-order singles and doubles.
        for ki in range(nkpts):
            kj = ki
            for kl in range(nkpts):
                kd = kconserv[kj, ki, kl]
                M_ij[ki] += 2. * einsum(
                    'ld,ldji->ij',
                    t1_2[kl], eris_ovoo[kl, kd, kj]).conj()
                M_ij[ki] -= einsum(
                    'ld,jdli->ij',
                    t1_2[kl], eris_ovoo[kj, kd, kl]).conj()

                kd = kconserv[ki, kj, kl]
                M_ij[ki] += 2. * einsum(
                    'ld,ldij->ij',
                    t1_2[kl].conj(), eris_ovoo[kl, kd, ki].conj()).conj()
                M_ij[ki] -= einsum(
                    'ld,idlj->ij',
                    t1_2[kl].conj(), eris_ovoo[ki, kd, kl].conj()).conj()

                for kd in range(nkpts):
                    t2_1 = self.t2[0]

                    ke = kconserv[kj, kd, kl]
                    t2_2_ild = self.t2[1][ki, kl, kd]
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'ilde,jdle->ij',
                        t2_2_ild, eris_ovov[kj, kd, kl]).conj()
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'ilde,jeld->ij',
                        t2_2_ild, eris_ovov[kj, ke, kl]).conj()
                    M_ij[ki] += 0.5 * einsum(
                        'ilde,jdle->ij',
                        t2_2_ild, eris_ovov[kj, kd, kl]).conj()
                    del t2_2_ild

                    t2_2_lid = self.t2[1][kl, ki, kd]
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'lide,jdle->ij',
                        t2_2_lid, eris_ovov[kj, kd, kl]).conj()
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'lide,jeld->ij',
                        t2_2_lid, eris_ovov[kj, ke, kl]).conj()

                    t2_2_jld = self.t2[1][kj, kl, kd]
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'jlde,leid->ij',
                        t2_2_jld.conj(), eris_ovov[kl, ke, ki].conj()).conj()
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'jlde,ield->ij',
                        t2_2_jld.conj(), eris_ovov[ki, ke, kl].conj()).conj()
                    M_ij[ki] += 0.5 * einsum(
                        'jlde,leid->ij',
                        t2_2_jld.conj(), eris_ovov[kl, ke, ki].conj()).conj()

                    t2_2_ljd = self.t2[1][kl, kj, kd]
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'ljde,leid->ij',
                        t2_2_ljd.conj(), eris_ovov[kl, ke, ki].conj()).conj()
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'ljde,ield->ij',
                        t2_2_ljd.conj(), eris_ovov[ki, ke, kl].conj()).conj()

            # Contract pairs of doubles into mixed hole-particle intermediates.
            for km, ke, kd in kpts_helper.loop_kkk(nkpts):
                t2_1 = self.t2[0]

                kl = kconserv[kd, km, ke]
                kf = kconserv[kj, kd, kl]
                temp_t2_v_1 = einsum(
                    'lmde,jldf->mejf',
                    t2_1[kl, km, kd].conj(), t2_1[kj, kl, kd])
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'mejf,ifem->ij',
                    temp_t2_v_1, eris_ovvo[ki, kf, ke])
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'meif,jfem->ij',
                    temp_t2_v_1.conj(), eris_ovvo[kj, kf, ke].conj())
                M_ij[ki] += 0.5 * einsum(
                    'mejf,imef->ij',
                    temp_t2_v_1, eris_oovv[ki, km, ke])
                M_ij[ki] += 0.5 * einsum(
                    'meif,jmef->ij',
                    temp_t2_v_1.conj(), eris_oovv[kj, km, ke].conj())

                temp_t2_v_new = einsum(
                    'mlde,ljdf->mejf',
                    t2_1[km, kl, kd].conj(), t2_1[kl, kj, kd])
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'mejf,ifem->ij',
                    temp_t2_v_new, eris_ovvo[ki, kf, ke])
                M_ij[ki] += 0.5 * einsum(
                    'mejf,imef->ij',
                    temp_t2_v_new, eris_oovv[ki, km, ke])
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'meif,jfem->ij',
                    temp_t2_v_new.conj(), eris_ovvo[kj, kf, ke].conj())
                M_ij[ki] += 0.5 * einsum(
                    'meif,jmef->ij',
                    temp_t2_v_new.conj(), eris_oovv[kj, km, ke].conj())
                del temp_t2_v_new

                temp_t2_v_2 = einsum(
                    'lmde,ljdf->mejf',
                    t2_1[kl, km, kd].conj(), t2_1[kl, kj, kd])
                M_ij[ki] += 0.5 * 4 * einsum(
                    'mejf,ifem->ij',
                    temp_t2_v_2, eris_ovvo[ki, kf, ke])
                M_ij[ki] += 0.5 * 4 * einsum(
                    'meif,jfem->ij',
                    temp_t2_v_2.conj(), eris_ovvo[kj, kf, ke].conj())
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'meif,jmef->ij',
                    temp_t2_v_2.conj(), eris_oovv[kj, km, ke].conj())
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'mejf,imef->ij',
                    temp_t2_v_2, eris_oovv[ki, km, ke])
                del temp_t2_v_2

                temp_t2_v_3 = einsum(
                    'mlde,jldf->mejf',
                    t2_1[km, kl, kd].conj(), t2_1[kj, kl, kd])
                M_ij[ki] += 0.5 * einsum(
                    'mejf,ifem->ij',
                    temp_t2_v_3, eris_ovvo[ki, kf, ke])
                M_ij[ki] += 0.5 * einsum(
                    'meif,jfem->ij',
                    temp_t2_v_3.conj(), eris_ovvo[kj, kf, ke].conj())
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'meif,jmef->ij',
                    temp_t2_v_3.conj(), eris_oovv[kj, km, ke].conj())
                M_ij[ki] -= 0.5 * 2 * einsum(
                    'mejf,imef->ij',
                    temp_t2_v_3, eris_oovv[ki, km, ke])
                del temp_t2_v_3

            # Trace doubles pairs over internal lines for two-index
            # intermediates.
            for km, ke, kd in kpts_helper.loop_kkk(nkpts):

                kl = kconserv[kd, km, ke]
                kf = kconserv[kl, kd, km]
                temp_t2_v_8 = einsum(
                    'lmdf,lmde->fe',
                    t2_1[kl, km, kd], t2_1[kl, km, kd].conj())
                M_ij[ki] += 3.0 * einsum(
                    'fe,jief->ij',
                    temp_t2_v_8, eris_oovv[kj, ki, ke]).conj()
                M_ij[ki] -= 1.5 * einsum(
                    'fe,jfei->ij',
                    temp_t2_v_8, eris_ovvo[kj, kf, ke]).conj()
                M_ij[ki] += einsum(
                    'ef,jief->ij',
                    temp_t2_v_8.T, eris_oovv[kj, ki, ke]).conj()
                M_ij[ki] -= 0.5 * einsum(
                    'ef,jfei->ij',
                    temp_t2_v_8.T, eris_ovvo[kj, kf, ke]).conj()
                del temp_t2_v_8

                temp_t2_v_9 = einsum(
                    'lmdf,mlde->fe',
                    t2_1[kl, km, kd], t2_1[km, kl, kd].conj())
                M_ij[ki] -= 1.0 * einsum(
                    'fe,jief->ij',
                    temp_t2_v_9, eris_oovv[kj, ki, ke]).conj()
                M_ij[ki] -= 1.0 * einsum(
                    'ef,jief->ij',
                    temp_t2_v_9.T, eris_oovv[kj, ki, ke]).conj()
                M_ij[ki] += 0.5 * einsum(
                    'fe,jfei->ij',
                    temp_t2_v_9, eris_ovvo[kj, kf, ke]).conj()
                M_ij[ki] += 0.5 * einsum(
                    'ef,jfei->ij',
                    temp_t2_v_9.T, eris_ovvo[kj, kf, ke]).conj()
                del temp_t2_v_9

                kl = kconserv[kd, km, ke]
                kn = kconserv[kd, kl, ke]
                temp_t2_v_10 = einsum(
                    'lnde,lmde->nm',
                    t2_1[kl, kn, kd], t2_1[kl, km, kd].conj())
                M_ij[ki] -= 3.0 * einsum(
                    'nm,jinm->ij',
                    temp_t2_v_10, eris_oooo[kj, ki, kn]).conj()
                M_ij[ki] -= 1.0 * einsum(
                    'mn,jinm->ij',
                    temp_t2_v_10.T, eris_oooo[kj, ki, kn]).conj()
                M_ij[ki] += 1.5 * einsum(
                    'nm,jmni->ij',
                    temp_t2_v_10, eris_oooo[kj, km, kn]).conj()
                M_ij[ki] += 0.5 * einsum(
                    'mn,jmni->ij',
                    temp_t2_v_10.T, eris_oooo[kj, km, kn]).conj()
                del temp_t2_v_10

                temp_t2_v_11 = einsum(
                    'lnde,mlde->nm',
                    t2_1[kl, kn, kd], t2_1[km, kl, kd].conj())
                M_ij[ki] += 1.0 * einsum(
                    'nm,jinm->ij',
                    temp_t2_v_11, eris_oooo[kj, ki, kn]).conj()
                M_ij[ki] -= 0.5 * einsum(
                    'nm,jmni->ij',
                    temp_t2_v_11, eris_oooo[kj, km, kn]).conj()
                M_ij[ki] -= 0.5 * einsum(
                    'mn,jmni->ij',
                    temp_t2_v_11.T, eris_oooo[kj, km, kn]).conj()
                M_ij[ki] += 1.0 * einsum(
                    'mn,jinm->ij',
                    temp_t2_v_11.T, eris_oooo[kj, ki, kn]).conj()
                del temp_t2_v_11

            # Close the occupied intermediates with four-hole integrals.
            for km, ke, kd in kpts_helper.loop_kkk(nkpts):
                t2_1 = self.t2[0]
                kl = kconserv[kd, km, ke]
                kn = kconserv[kd, ki, ke]
                temp_t2_v_12 = einsum(
                    'inde,lmde->inlm',
                    t2_1[ki, kn, kd].conj(), t2_1[kl, km, kd])
                M_ij[ki] += 0.5 * 1.25 * einsum(
                    'inlm,jlnm->ij',
                    temp_t2_v_12, eris_oooo[kj, kl, kn].conj())
                M_ij[ki] -= 0.5 * 0.25 * einsum(
                    'inlm,jmnl->ij',
                    temp_t2_v_12, eris_oooo[kj, km, kn].conj())

                M_ij[ki] += 0.5 * 1.25 * einsum(
                    'jnlm,ilnm->ij',
                    temp_t2_v_12.conj(), eris_oooo[ki, kl, kn])
                M_ij[ki] -= 0.5 * 0.25 * einsum(
                    'jnlm,imnl->ij',
                    temp_t2_v_12.conj(), eris_oooo[ki, km, kn])
                del temp_t2_v_12

                temp_t2_v_12_1 = einsum(
                    'nide,mlde->inlm',
                    t2_1[kn, ki, kd].conj(), t2_1[km, kl, kd])
                M_ij[ki] += 0.5 * 0.25 * einsum(
                    'inlm,jlnm->ij',
                    temp_t2_v_12_1, eris_oooo[kj, kl, kn].conj())
                M_ij[ki] -= 0.5 * 0.25 * einsum(
                    'inlm,jmnl->ij',
                    temp_t2_v_12_1, eris_oooo[kj, km, kn].conj())
                M_ij[ki] += 0.5 * 0.25 * einsum(
                    'jnlm,ilnm->ij',
                    temp_t2_v_12_1.conj(), eris_oooo[ki, kl, kn])
                M_ij[ki] -= 0.5 * 0.25 * einsum(
                    'jnlm,imnl->ij',
                    temp_t2_v_12_1.conj(), eris_oooo[ki, km, kn])

                temp_t2_v_13 = einsum(
                    'inde,mlde->inml',
                    t2_1[ki, kn, kd].conj(), t2_1[km, kl, kd])
                M_ij[ki] -= 0.5 * 0.5 * einsum(
                    'inml,jlnm->ij',
                    temp_t2_v_13, eris_oooo[kj, kl, kn].conj())
                M_ij[ki] += 0.5 * 0.25 * einsum(
                    'inml,jmnl->ij',
                    temp_t2_v_13, eris_oooo[kj, km, kn].conj())

                M_ij[ki] -= 0.5 * 0.5 * einsum(
                    'jnml,ilnm->ij',
                    temp_t2_v_13.conj(), eris_oooo[ki, kl, kn])
                M_ij[ki] += 0.5 * 0.25 * einsum(
                    'jnml,imnl->ij',
                    temp_t2_v_13.conj(), eris_oooo[ki, km, kn])
                del temp_t2_v_13

                temp_t2_v_13_1 = einsum(
                    'nide,lmde->inml',
                    t2_1[kn, ki, kd].conj(), t2_1[kl, km, kd])
                M_ij[ki] += 0.5 * 0.25 * einsum(
                    'inml,jmnl->ij',
                    temp_t2_v_13_1, eris_oooo[kj, km, kn].conj())
                M_ij[ki] += 0.5 * 0.25 * einsum(
                    'jnml,imnl->ij',
                    temp_t2_v_13_1.conj(), eris_oooo[ki, km, kn])
                del temp_t2_v_13_1
        return M_ij

    def get_diag(self, kshift, M_ij=None, eris=None):
        r"""Construct the ionization Davidson diagonal.

        Singles use the diagonal of -M_ij[kshift]. Doubles use the zeroth-order
        difference :math:`\epsilon_a-\epsilon_i-\epsilon_j`. Higher-order
        doubles interactions remain in matvec(). Inactive padded components
        receive a large positive energy so they do not seed low-energy roots.

        Args:
            kshift (int): Charged momentum sector.
            M_ij (ndarray, optional): Singles intermediate of shape (nkpts,
                nocc, nocc). None builds it with get_imds(eris=eris).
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
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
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
            >>> singles_ham = np.array([-0.75, -0.45]).reshape(2, 1, 1)
            >>> diagonal = KRADCIP.get_diag(model, 0, M_ij=singles_ham)
            >>> diagonal.round(2).tolist()
            [0.75, 1.8, 1.2, 1.7, 1.7]
        """
        return charged_diagonal(
            self, kshift, M_ij, eris, self.e_occ, self.e_vir,
            KRADCIP._pole_sign)

    @staticmethod
    def _apply_base(ctx, kj, kk, r1, r2, sigma1, sigma2):
        """Couple a hole to two holes and one particle.

        Args:
            ctx (MomentumContractions): Integrals, energies and mesh maps.
            kj, kk (ndarray): Equal-length vectors of free mesh indices.
            r1 (ndarray): Trial singles of length nocc.
            r2 (ndarray): Trial doubles (nkpts, nkpts, nvir, nocc, nocc).
            sigma1 (ndarray): Writable singles, accumulated in place.
            sigma2 (ndarray): Writable doubles with the same axes as r2.

        Returns:
            None: Initialize each selected doubles row exactly once.
        """
        contract = ctx.contract_batch
        ka = ctx.kconserv[kk, ctx.kshift, kj]
        direct = gather(ctx, 'ovoo', (kj, ka, kk))
        exchange = gather(ctx, 'ovoo', (kk, ka, kj)).swapaxes(1, 3)
        sigma1 += contract(
            'tjaki,tajk->i', (2 * direct - exchange).conj(), r2[ka, kj])
        e_occ, e_vir = ctx.data['eo'], ctx.data['ev']
        energy_gap = (e_occ[kj, None, :, None] + e_occ[kk, None, None, :]
                - e_vir[ka, :, None, None])
        sigma2[ka, kj] = energy_gap * r2[ka, kj] + contract(
            'tjaki,i->tajk', direct, r1)

    @staticmethod
    def _apply_doubles(ctx, kj, kk, kh, r2, sigma2):
        """First-order doubles interaction shared by IP-ADC(2)-x and IP-ADC(3).

        Args:
            ctx (MomentumContractions): Integrals, energies and mesh maps.
            kj, kk, kh (ndarray): Equal-length vectors of free mesh indices.
            r2 (ndarray): Trial doubles (nkpts, nkpts, nvir, nocc, nocc).
            sigma2 (ndarray): Writable doubles with the same axes as r2.

        Returns:
            None: Sum repeated rows over the internal momentum.
        """
        contract, conserve = ctx.contract_batch, ctx.kconserv
        ka = conserve[kk, ctx.kshift, kj]
        ki = conserve[kj, kh, kk]
        block = -0.5 * contract(
            'tkijh,tahi->tajk', gather(ctx, 'oooo', (kk, ki, kj)), r2[ka, kh])
        block -= 0.5 * contract(
            'tkhji,taih->tajk', gather(ctx, 'oooo', (kk, kh, kj)), r2[ka, ki])
        # The two equivalent internal-hole sums have identical dummy indices.
        kb = conserve[ka, kk, kh]
        block += contract(
            'tkhba,tbjh->tajk', gather(ctx, 'oovv', (kk, kh, kb)), r2[kb, kj])
        kb = conserve[ka, kj, kh]
        block += contract(
            'tjhba,tbhk->tajk', gather(ctx, 'oovv', (kj, kh, kb)), r2[kb, kh])
        ovvo = gather(ctx, 'ovvo', (kj, ka, kb))
        block += contract('tjabh,tbkh->tajk', ovvo, r2[kb, kk])
        block -= 2 * contract('tjabh,tbhk->tajk', ovvo, r2[kb, kh])
        np.add.at(sigma2, (ka, kj), block)

    @staticmethod
    def _apply_third(ctx, kj, kk, kb, r1, r2, sigma1, sigma2):
        """Second-order singles-doubles couplings for IP-ADC(3).

        Args:
            ctx (MomentumContractions): Integrals, energies and mesh maps.
            kj, kk, kb (ndarray): Equal-length vectors of free mesh indices.
            r1 (ndarray): Trial singles of length nocc.
            r2 (ndarray): Trial doubles (nkpts, nkpts, nvir, nocc, nocc).
            sigma1 (ndarray): Writable singles, accumulated in place.
            sigma2 (ndarray): Writable doubles with the same axes as r2.

        Returns:
            None: Add both directions of the dressed coupling.
        """
        contract, conserve = ctx.contract_batch, ctx.kconserv
        ka = conserve[kj, ctx.kshift, kk]
        kd = conserve[kj, kb, kk]
        ki = conserve[kd, ka, kb]
        direct = gather(ctx, 't2_1', (kj, kk, kb))
        exchange = gather(ctx, 't2_1', (kk, kj, kb)).swapaxes(1, 2)
        r2_diff = r2[ka, kj] - r2[ka, kk].swapaxes(2, 3)
        pair = contract('tjkbd,tajk->tabd', direct, r2[ka, kj])
        antisym = 0.25 * contract(
            'tjkbd,tajk->tabd', direct - exchange, r2_diff)
        ovvv = gather(ctx, 'ovvv', (ki, kd, ka))
        sigma1 += contract('tabd,tidab->i', pair + antisym, ovvv)
        sigma1 -= contract(
            'tabd,tibad->i', antisym, gather(ctx, 'ovvv', (ki, kb, ka)))
        virtual = contract('i,tidab->tdba', r1, ovvv.conj())
        block = contract('tdba,tjkbd->tajk', virtual, direct.conj())

        # The two occupied contractions coincide after interchanging j and k.
        kh = conserve[ka, kj, kb]
        ki = conserve[kk, kh, kb]
        t2_block = gather(ctx, 't2_1', (kj, kh, ka))
        t2_diff = t2_block - gather(ctx, 't2_1', (kh, kj, ka)).swapaxes(1, 2)
        mixed = contract(
            'thjba,tajk->tbhk', gather(ctx, 't2_1', (kh, kj, kb)), r2[ka, kj])
        mixed += contract('tjhab,tajk->tbhk', t2_diff, r2_diff)
        forward = contract('tjhab,tajk->tbhk', t2_diff, r2[ka, kj])
        forward += contract('tjhab,tajk->tbhk', t2_block, r2_diff)
        reverse = contract(
            'tjhba,takj->tbhk', gather(ctx, 't2_1', (kj, kh, kb)), r2[ka, kk])
        sigma1 += contract(
            'tbhk,thbik->i', mixed + forward,
            gather(ctx, 'ovoo', (kh, kb, ki)))
        sigma1 -= contract(
            'tbhk,tibhk->i', mixed + reverse,
            gather(ctx, 'ovoo', (ki, kb, kh)))

        # Reverse coupling. Here the third free momentum is an occupied line.
        kh = kb
        kb = conserve[kj, ka, kh]
        ki = conserve[kk, kh, kb]
        left = contract(
            'i,thbik->tkbh', r1, gather(ctx, 'ovoo', (kh, kb, ki)).conj())
        right = contract(
            'i,tibhk->tkbh', r1, gather(ctx, 'ovoo', (ki, kb, kh)).conj())
        t2_block = gather(ctx, 't2_1', (kh, kj, kb))
        block += contract('tkbh,thjba->tajk', left - right, t2_block.conj())
        t2_diff = (gather(ctx, 't2_1', (kj, kh, ka))
                - gather(ctx, 't2_1', (kh, kj, ka)).swapaxes(1, 2))
        block += contract('tkbh,tjhab->tajk', left, t2_diff.conj())
        kb = conserve[kk, ka, kh]
        ki = conserve[kj, kh, kb]
        right = contract(
            'i,tibhj->tjbh', r1, gather(ctx, 'ovoo', (ki, kb, kh)).conj())
        t2_block = gather(ctx, 't2_1', (kk, kh, kb))
        block -= contract('tjbh,tkhba->tajk', right, t2_block.conj())
        np.add.at(sigma2, (ka, kj), block)

    def matvec(self, kshift, M_ij=None, eris=None):
        r"""Return a callable applying the ionization effective Hamiltonian.

        The callable evaluates :math:`\sigma=M(k)r` with the requested ADC
        order, retaining independent k axes instead of forming a dense matrix.
        Its doubles block has shape (nkpts, nkpts, nvir, nocc, nocc); the
        independent k axes are
        (k_a, k_i), the orbital axes are (a, i, j), and k_j = kconserv[kshift,
        k_i, k_a].

        Args:
            kshift (int): Charged momentum sector.
            M_ij (ndarray, optional): Singles intermediate from get_imds().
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
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = kadc_rhf.KRADCIP(kmf).run(0)
            >>> with mykradcip.ao2mo() as eris:
            ...     action = mykradcip.matvec(
            ...         0, mykradcip.get_imds(eris), eris)
            ...     sigma = action(np.ones(mykradcip.vector_size()))
            >>> sigma.shape
            (5,)
        """
        return self._charged_action(kshift, M_ij, eris)

    def _stream_action(self, kshift, M_ij, eris, madelung):
        """Build the memory-bounded IP action from orbital slices."""
        method = self.method
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        kconserv = self.khelper.kconserv
        e_occ, e_vir = self.e_occ, self.e_vir
        singles_shape = self.singles_shape
        doubles_shape = self.doubles_shape

        def sigma_(r):
            r"""Apply the captured ionization Hamiltonian to one trial vector.

            Args:
                r (ndarray): Flat vector of length vector_size(), ordered as
                    one-hole amplitudes followed by the C-flattened
                    two-hole/one-particle block. The input is not modified.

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
                M_ij[kshift], r, singles_shape, doubles_shape,
                np.result_type(M_ij, r, complex), zero_doubles=True)

            # Couple the two-hole/one-particle amplitudes back to singles.
            eris_ovoo = eris.ovoo
            for kj in range(nkpts):
                for kk in range(nkpts):
                    ka = kconserv[kk, kshift, kj]
                    ki = kconserv[kj, kk, ka]

                    s1 += 2. * einsum(
                        'jaki,ajk->i',
                        eris_ovoo[kj, ka, kk].conj(), r2[ka, kj])
                    s1 -= einsum(
                        'kaji,ajk->i',
                        eris_ovoo[kk, ka, kj].conj(), r2[ka, kj])
                    # Accumulate the reverse coupling in the doubles rows.
                    s2[ka, kj] += einsum(
                        'jaki,i->ajk',
                        eris_ovoo[kj, ka, kk], r1)

                    # Apply the independent-orbital energies to the IP doubles.
                    s2[ka, kj] -= einsum('a,ajk->ajk', e_vir[ka], r2[ka, kj])
                    s2[ka, kj] += einsum('j,ajk->ajk', e_occ[kj], r2[ka, kj])
                    s2[ka, kj] += einsum('k,ajk->ajk', e_occ[kk], r2[ka, kj])

            # ADC(2)-x and ADC(3) also couple distinct doubles configurations.
            if (method == "adc(2)-x" or method == "adc(3)"):

                eris_oooo = eris.oooo
                eris_oovv = eris.oovv
                eris_ovvo = eris.ovvo

                for kj in range(nkpts):
                    for kk in range(nkpts):
                        ka = kconserv[kk, kshift, kj]
                        for kl in range(nkpts):
                            ki = kconserv[kj, kl, kk]

                            s2[ka, kj] -= 0.5 * einsum(
                                'kijl,ali->ajk',
                                eris_oooo[kk, ki, kj], r2[ka, kl])
                            s2[ka, kj] -= 0.5 * einsum(
                                'klji,ail->ajk',
                                eris_oooo[kk, kl, kj], r2[ka, ki])

                        for kl in range(nkpts):
                            kb = kconserv[ka, kk, kl]
                            s2[ka, kj] += 0.5 * einsum(
                                'klba,bjl->ajk',
                                eris_oovv[kk, kl, kb], r2[kb, kj])

                            kb = kconserv[kl, kj, ka]
                            s2[ka, kj] += 0.5 * einsum(
                                'jabl,bkl->ajk',
                                eris_ovvo[kj, ka, kb], r2[kb, kk])
                            s2[ka, kj] -= einsum(
                                'jabl,blk->ajk',
                                eris_ovvo[kj, ka, kb], r2[kb, kl])
                            kb = kconserv[ka, kj, kl]
                            s2[ka, kj] += 0.5 * einsum(
                                'jlba,blk->ajk',
                                eris_oovv[kj, kl, kb], r2[kb, kl])

                        for ki in range(nkpts):
                            kb = kconserv[ka, kk, ki]
                            s2[ka, kj] += 0.5 * einsum(
                                'kiba,bji->ajk',
                                eris_oovv[kk, ki, kb], r2[kb, kj])

                            kb = kconserv[ka, kj, ki]
                            s2[ka, kj] += 0.5 * einsum(
                                'jiba,bik->ajk',
                                eris_oovv[kj, ki, kb], r2[kb, ki])
                            s2[ka, kj] -= einsum(
                                'jabi,bik->ajk',
                                eris_ovvo[kj, ka, kb], r2[kb, ki])
                            kb = kconserv[ki, kj, ka]
                            s2[ka, kj] += 0.5 * einsum(
                                'jabi,bki->ajk',
                                eris_ovvo[kj, ka, kb], r2[kb, kk])

                if madelung is not None:
                    s2 += madelung * r2

            if (method == "adc(3)"):

                # Dress the singles-doubles coupling with ground-state
                # amplitudes.
                for kj in range(nkpts):
                    for kk in range(nkpts):
                        ka = kconserv[kj, kshift, kk]

                        for kb in range(nkpts):
                            kc = kconserv[kj, kb, kk]
                            t2_1 = self.t2[0]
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
                                chunk_size = self.chunk_size
                                chunk_size = min(chunk_size, nocc)
                                a = 0
                                for p in range(0, nocc, chunk_size):
                                    eris_ovvv = _ChemistsERIs.ovvv_df(
                                        eris.Lov[ki, kc],
                                        eris.Lvv[ka, kb],
                                        p,
                                        chunk_size).reshape(
                                        -1, nvir, nvir, nvir) / nkpts
                                    k = eris_ovvv.shape[0]
                                    s1[a:a + k] += einsum(
                                        'abc,icab->i',
                                        temp_1, eris_ovvv)
                                    s1[a:a + k] += einsum(
                                        'abc,icab->i',
                                        temp, eris_ovvv)
                                    del eris_ovvv
                                    eris_ovvv = _ChemistsERIs.ovvv_df(
                                        eris.Lov[ki, kb],
                                        eris.Lvv[ka, kc],
                                        p,
                                        chunk_size).reshape(
                                        -1, nvir, nvir, nvir) / nkpts
                                    s1[a:a + k] -= einsum(
                                        'abc,ibac->i',
                                        temp, eris_ovvv)
                                    del eris_ovvv
                                    a += k
                            else:
                                eris_ovvv = eris.ovvv
                                s1 += einsum(
                                    'abc,icab->i',
                                    temp_1, eris_ovvv[ki, kc, ka])
                                s1 += einsum(
                                    'abc,icab->i',
                                    temp, eris_ovvv[ki, kc, ka])
                                s1 -= einsum(
                                    'abc,ibac->i',
                                    temp, eris_ovvv[ki, kb, ka])
                                del eris_ovvv
                del temp
                del temp_1

                t2_1 = self.t2[0]

                for kj in range(nkpts):
                    for kk in range(nkpts):
                        ka = kconserv[kj, kshift, kk]
                        for kc in range(nkpts):
                            kb = kconserv[kj, kc, kk]
                            ki = kconserv[kb, ka, kc]
                            if eris.ovvv is None:
                                chunk_size = self.chunk_size
                                chunk_size = min(chunk_size, nocc)
                                # Contract the full occupied index across
                                # slices before applying the amplitudes.
                                temp = np.zeros((nvir,) * 3, dtype=s2.dtype)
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
                            s2[ka, kj] += einsum(
                                'cba,jkbc->ajk',
                                temp, t2_1[kj, kk, kb].conj())
                del temp

                for kj in range(nkpts):
                    for kk in range(nkpts):
                        ka = kconserv[kj, kshift, kk]
                        for kb in range(nkpts):
                            kl = kconserv[ka, kj, kb]

                            t2_1 = self.t2[0]
                            temp = einsum(
                                'ljba,ajk->blk',
                                t2_1[kl, kj, kb], r2[ka, kj])
                            temp_2 = einsum(
                                'jlba,akj->blk',
                                t2_1[kj, kl, kb], r2[ka, kk])
                            del t2_1

                            t2_1_jla = self.t2[0][kj, kl, ka]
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

                            t2_1_lja = self.t2[0][kl, kj, ka]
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
                            s1 += 0.5 * einsum(
                                'blk,lbik->i',
                                temp, eris_ovoo[kl, kb, ki])
                            s1 -= 0.5 * einsum(
                                'blk,iblk->i',
                                temp, eris_ovoo[ki, kb, kl])
                            s1 += 0.5 * einsum(
                                'blk,lbik->i',
                                temp_1, eris_ovoo[kl, kb, ki])
                            s1 -= 0.5 * einsum(
                                'blk,iblk->i',
                                temp_2, eris_ovoo[ki, kb, kl])
                            del temp
                            del temp_1
                            del temp_2

                        for kb in range(nkpts):
                            kl = kconserv[ka, kk, kb]

                            t2_1 = self.t2[0]

                            temp = -einsum(
                                'lkba,akj->blj',
                                t2_1[kl, kk, kb], r2[ka, kk])
                            temp_2 = -einsum(
                                'klba,ajk->blj',
                                t2_1[kk, kl, kb], r2[ka, kj])
                            del t2_1

                            t2_1_kla = self.t2[0][kk, kl, ka]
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

                            t2_1_lka = self.t2[0][kl, kk, ka]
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
                            s1 -= 0.5 * einsum(
                                'blj,lbij->i',
                                temp, eris_ovoo[kl, kb, ki])
                            s1 += 0.5 * einsum(
                                'blj,iblj->i',
                                temp, eris_ovoo[ki, kb, kl])
                            s1 -= 0.5 * einsum(
                                'blj,lbij->i',
                                temp_1, eris_ovoo[kl, kb, ki])
                            s1 += 0.5 * einsum(
                                'blj,iblj->i',
                                temp_2, eris_ovoo[ki, kb, kl])

                            del temp
                            del temp_1
                            del temp_2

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

                            t2_1 = self.t2[0]
                            s2[ka, kj] += einsum(
                                'kbl,ljba->ajk',
                                temp, t2_1[kl, kj, kb].conj())
                            s2[ka, kj] += einsum(
                                'kbl,jlab->ajk',
                                temp_1, t2_1[kj, kl, ka].conj())
                            s2[ka, kj] -= einsum(
                                'kbl,ljab->ajk',
                                temp_1, t2_1[kl, kj, ka].conj())

                            kb = kconserv[kk, ka, kl]
                            ki = kconserv[kj, kl, kb]
                            temp_2 = -einsum(
                                'i,iblj->jbl',
                                r1, eris_ovoo[ki, kb, kl].conj())
                            s2[ka, kj] += einsum(
                                'jbl,klba->ajk',
                                temp_2, t2_1[kk, kl, kb].conj())
                            del t2_1
            sigma *= -1
            log.timer_debug1('completed sigma vector calculation', *cput0)
            return sigma
        return sigma_

    def mask_frozen_ip(self, v1, v2, kshift, const=-LARGE_DENOM):
        r"""Replace inactive padding in charged vector blocks by a constant.

        The KMP2 padding maps identify the physical active indices remaining
        after frozen-orbital selection. Both orbital indices and the conserved
        k partner are checked for the two-hole/one-particle block.

        Args:
            v1 (ndarray): Singles vector of shape (nocc,).
            v2 (ndarray): Doubles tensor of shape (nkpts, nkpts, nvir, nocc,
                nocc).
            kshift (int): Sector determining the missing fourth momentum.
            const (scalar): Value for inactive components. The default is
                -LARGE_DENOM before the IP Hamiltonian sign reversal;
                use zero to mask input guesses.

        Returns:
            tuple[ndarray, ndarray]: Independent masked singles and doubles,
            with the original shapes and dtypes. Neither input is modified.

        Examples:
            For IP singles and doubles, ``solver.mask_frozen_ip(s, d, 0, 0)``
            zeros padded entries at the first k point.
        """
        nkpts = self.nkpts
        kconserv = self.khelper.kconserv

        # Get location of padded elements in occupied and virtual space
        nonzero_opadding, nonzero_vpadding = padding_k_idx(self)

        new_v1 = const * np.ones_like(v1)
        new_v2 = const * np.ones_like(v2)

        new_v1[nonzero_opadding[kshift]] = v1[nonzero_opadding[kshift]]
        for ka in range(nkpts):
            for ki in range(nkpts):
                kj = kconserv[kshift, ki, ka]
                idx = np.ix_(
                    [ka],
                    [ki],
                    nonzero_vpadding[ka],
                    nonzero_opadding[ki],
                    nonzero_opadding[kj])
                new_v2[idx] = v2[idx]

        return (new_v1, new_v2)

    def get_trans_moments_orbital(self, orb, kshift):
        r"""Build the effective ionization transition vector for one MO.

        Ground-state amplitudes dress the leading one-hole transition
        and introduce two-hole/one-particle components. Optional higher-order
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
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = kadc_rhf.KRADCIP(kmf).run(0)
            >>> mykradcip.get_trans_moments_orbital(0, 0).shape
            (5,)
        """
        self.method = check_implemented(self.method)

        method = self.method
        nkpts = self.nkpts
        nocc = self.nocc
        nvir = self.nvir
        t2_1 = self.t2[0]

        idn_occ = np.identity(nocc)

        T1 = np.zeros(nocc, dtype=np.complex128)
        T2 = np.zeros((nkpts, nkpts, nvir, nocc, nocc), dtype=np.complex128)

        # Build the leading one-hole transition amplitudes.
        if orb < nocc:
            T1 += idn_occ[orb, :]
            for kk in range(nkpts):
                for kc in range(nkpts):
                    kd = self.khelper.kconserv[kk, kc, kshift]
                    ki = self.khelper.kconserv[kc, kk, kd]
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
            if (self.approx_trans_moments is False or self.method == "adc(3)"):
                t1_2 = self.t1[0]
                T1 += t1_2[kshift][:, (orb - nocc)]

            # Add the two-hole/one-particle transition amplitudes.
            for ki in range(nkpts):
                for kj in range(nkpts):
                    ka = self.khelper.kconserv[kj, kshift, ki]

                    t2_1_t = -t2_1[ki, kj, ka].transpose(2, 3, 1, 0)
                    T2[ka, kj] += t2_1_t[:, orb - nocc, :, :]

            del t2_1_t
        # Include second-order doubles in the higher-order transitions.
        if (self.method == 'adc(2)-x' and self.approx_trans_moments is False
            or self.method == 'adc(3)'):
            t2_2 = self.t2[1]

            if orb >= nocc:
                for ki in range(nkpts):
                    for kj in range(nkpts):
                        ka = self.khelper.kconserv[kj, kshift, ki]

                        t2_2_t = -t2_2[ki, kj, ka].transpose(2, 3, 1, 0)
                        T2[ka, kj] += t2_2_t[:, orb - nocc, :, :]

        # Dress the one-hole transition at third order.
        if (method == 'adc(3)'):
            if orb < nocc:
                for kk in range(nkpts):
                    for kc in range(nkpts):
                        kd = self.khelper.kconserv[kk, kc, kshift]
                        ki = self.khelper.kconserv[kd, kk, kc]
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

            del t2_2
        del t2_1

        return self._transition_vector(kshift, T1, T2)

    make_rdm1_eigenvectors = kadc_ip_rdm.make_rdm1_eigenvectors
    make_rdm1_eigenvectors_slow = kadc_ip_rdm.make_rdm1_eigenvectors_slow

    @property
    def singles_shape(self):
        r"""Describe the IP singles block before C-order flattening.

        Returns:
            tuple[int]: (nocc,), including active-space padding. The selected
            momentum sector fixes the one-hole momentum.

        Examples:
            Reshape the singles part of a sector vector with
            ``vector[:solver.n_singles].reshape(solver.singles_shape)``.
        """
        return (self.nocc,)

    @property
    def doubles_shape(self):
        r"""Return the IP doubles shape in the matrix-action axis order.

        Returns:
            tuple[int]: nkpts, nkpts, nvir, nocc, nocc,
            including padding; the sector fixes the unstored third momentum.

        Examples:
            Reshape ``vector[solver.n_singles:]`` to ``solver.doubles_shape``
            to recover the momentum and orbital axes.
        """
        return (self.nkpts, self.nkpts, self.nvir, self.nocc, self.nocc)

    _mask_frozen = mask_frozen_ip
