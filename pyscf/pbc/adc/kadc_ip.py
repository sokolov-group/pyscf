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
from pyscf.pbc import tools
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_base import _KRADCCharged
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

    def renormalize_eigenvectors(self, kshift, U, nroots=None):
        r"""Normalize charged eigenvectors in the spin-adapted ADC metric.

        The metric is :math:`U_1^\dagger U_1+2U_2^\dagger U_2
        -U_2^\dagger P U_2`, where P exchanges the two
        holes, including their orbital and k indices.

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
            >>> vectors = np.zeros((mykradcip.vector_size(), 1), dtype=complex)
            >>> vectors[0, 0] = 2
            >>> normalized = mykradcip.renormalize_eigenvectors(0, vectors, 1)
            >>> float(abs(normalized[0, 0]))
            1.0
        """
        if nroots is None:
            nroots = self.nroots
        nkpts = self.nkpts
        nocc = self.t2[0].shape[3]
        n_singles = nocc
        nvir = self.nvir

        # Use the spin-adapted doubles norm, including hole exchange.
        for I in range(U.shape[1]):
            U1 = U[:n_singles, I]
            U2 = U[n_singles:, I].reshape(nkpts, nkpts, nvir, nocc, nocc)
            UdotU = np.dot(U1.conj().ravel(), U1.ravel())
            for kj in range(nkpts):
                for kk in range(nkpts):
                    ka = self.khelper.kconserv[kj, kshift, kk]
                    UdotU += 2.0 * np.dot(
                        U2[ka, kj].conj().ravel(), U2[ka, kj].ravel()
                    ) - np.dot(
                        U2[ka, kj].conj().ravel(),
                        U2[ka, kk].transpose(0, 2, 1).ravel())
            U[:, I] /= np.sqrt(UdotU)

        U = U.reshape(-1, nroots)

        return U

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
                        t2_block, eris_ovov[kj, kd, kl])
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'ilde,jeld->ij',
                        t2_block, eris_ovov[kj, ke, kl])
                    M_ij[ki] += 0.5 * einsum(
                        'ilde,jdle->ij',
                        t2_block, eris_ovov[kj, kd, kl])

                    t2_block = t2_1[kl, ki, kd]
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'lide,jdle->ij',
                        t2_block, eris_ovov[kj, kd, kl])
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'lide,jeld->ij',
                        t2_block, eris_ovov[kj, ke, kl])

                    t2_block = t2_1[kj, kl, kd]
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'jlde,idle->ij',
                        t2_block.conj(), eris_ovov[ki, kd, kl].conj())
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'jlde,ield->ij',
                        t2_block.conj(), eris_ovov[ki, ke, kl].conj())
                    M_ij[ki] += 0.5 * einsum(
                        'jlde,idle->ij',
                        t2_block.conj(), eris_ovov[ki, kd, kl].conj())

                    t2_block = t2_1[kl, kj, kd]
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'ljde,idle->ij',
                        t2_block.conj(), eris_ovov[ki, kd, kl].conj())
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'ljde,ield->ij',
                        t2_block.conj(), eris_ovov[ki, ke, kl].conj())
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
                    t1_2[kl], eris_ovoo[kl, kd, kj])
                M_ij[ki] -= einsum(
                    'ld,jdli->ij',
                    t1_2[kl], eris_ovoo[kj, kd, kl])

                kd = kconserv[ki, kj, kl]
                M_ij[ki] += 2. * einsum(
                    'ld,ldij->ij',
                    t1_2[kl].conj(), eris_ovoo[kl, kd, ki].conj())
                M_ij[ki] -= einsum(
                    'ld,idlj->ij',
                    t1_2[kl].conj(), eris_ovoo[ki, kd, kl].conj())

                for kd in range(nkpts):
                    t2_1 = self.t2[0]

                    ke = kconserv[kj, kd, kl]
                    t2_2_ild = self.t2[1][ki, kl, kd]
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'ilde,jdle->ij',
                        t2_2_ild, eris_ovov[kj, kd, kl])
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'ilde,jeld->ij',
                        t2_2_ild, eris_ovov[kj, ke, kl])
                    M_ij[ki] += 0.5 * einsum(
                        'ilde,jdle->ij',
                        t2_2_ild, eris_ovov[kj, kd, kl])
                    del t2_2_ild

                    t2_2_lid = self.t2[1][kl, ki, kd]
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'lide,jdle->ij',
                        t2_2_lid, eris_ovov[kj, kd, kl])
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'lide,jeld->ij',
                        t2_2_lid, eris_ovov[kj, ke, kl])

                    t2_2_jld = self.t2[1][kj, kl, kd]
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'jlde,leid->ij',
                        t2_2_jld.conj(), eris_ovov[kl, ke, ki].conj())
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'jlde,ield->ij',
                        t2_2_jld.conj(), eris_ovov[ki, ke, kl].conj())
                    M_ij[ki] += 0.5 * einsum(
                        'jlde,leid->ij',
                        t2_2_jld.conj(), eris_ovov[kl, ke, ki].conj())

                    t2_2_ljd = self.t2[1][kl, kj, kd]
                    M_ij[ki] -= 0.5 * 0.5 * einsum(
                        'ljde,leid->ij',
                        t2_2_ljd.conj(), eris_ovov[kl, ke, ki].conj())
                    M_ij[ki] += 0.5 * 0.5 * einsum(
                        'ljde,ield->ij',
                        t2_2_ljd.conj(), eris_ovov[ki, ke, kl].conj())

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
                    temp_t2_v_8, eris_oovv[kj, ki, ke])
                M_ij[ki] -= 1.5 * einsum(
                    'fe,jfei->ij',
                    temp_t2_v_8, eris_ovvo[kj, kf, ke])
                M_ij[ki] += einsum(
                    'ef,jief->ij',
                    temp_t2_v_8.T, eris_oovv[kj, ki, ke])
                M_ij[ki] -= 0.5 * einsum(
                    'ef,jfei->ij',
                    temp_t2_v_8.T, eris_ovvo[kj, kf, ke])
                del temp_t2_v_8

                temp_t2_v_9 = einsum(
                    'lmdf,mlde->fe',
                    t2_1[kl, km, kd], t2_1[km, kl, kd].conj())
                M_ij[ki] -= 1.0 * einsum(
                    'fe,jief->ij',
                    temp_t2_v_9, eris_oovv[kj, ki, ke])
                M_ij[ki] -= 1.0 * einsum(
                    'ef,jief->ij',
                    temp_t2_v_9.T, eris_oovv[kj, ki, ke])
                M_ij[ki] += 0.5 * einsum(
                    'fe,jfei->ij',
                    temp_t2_v_9, eris_ovvo[kj, kf, ke])
                M_ij[ki] += 0.5 * einsum(
                    'ef,jfei->ij',
                    temp_t2_v_9.T, eris_ovvo[kj, kf, ke])
                del temp_t2_v_9

                kl = kconserv[kd, km, ke]
                kn = kconserv[kd, kl, ke]
                temp_t2_v_10 = einsum(
                    'lnde,lmde->nm',
                    t2_1[kl, kn, kd], t2_1[kl, km, kd].conj())
                M_ij[ki] -= 3.0 * einsum(
                    'nm,jinm->ij',
                    temp_t2_v_10, eris_oooo[kj, ki, kn])
                M_ij[ki] -= 1.0 * einsum(
                    'mn,jinm->ij',
                    temp_t2_v_10.T, eris_oooo[kj, ki, kn])
                M_ij[ki] += 1.5 * einsum(
                    'nm,jmni->ij',
                    temp_t2_v_10, eris_oooo[kj, km, kn])
                M_ij[ki] += 0.5 * einsum(
                    'mn,jmni->ij',
                    temp_t2_v_10.T, eris_oooo[kj, km, kn])
                del temp_t2_v_10

                temp_t2_v_11 = einsum(
                    'lnde,mlde->nm',
                    t2_1[kl, kn, kd], t2_1[km, kl, kd].conj())
                M_ij[ki] += 1.0 * einsum(
                    'nm,jinm->ij',
                    temp_t2_v_11, eris_oooo[kj, ki, kn])
                M_ij[ki] -= 0.5 * einsum(
                    'nm,jmni->ij',
                    temp_t2_v_11, eris_oooo[kj, km, kn])
                M_ij[ki] -= 0.5 * einsum(
                    'mn,jmni->ij',
                    temp_t2_v_11.T, eris_oooo[kj, km, kn])
                M_ij[ki] += 1.0 * einsum(
                    'mn,jinm->ij',
                    temp_t2_v_11.T, eris_oooo[kj, ki, kn])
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
        log = logger.Logger(self.stdout, self.verbose)
        self.method = check_implemented(self.method)
        if M_ij is None:
            M_ij = self.get_imds(eris=eris)

        e_occ, e_vir = self.e_occ, self.e_vir
        diagonal = np.empty(self.vector_size(),
                            dtype=np.result_type(M_ij, e_occ, e_vir))
        # These views follow the same C-order layout as the matrix action.
        singles = diagonal[:self.n_singles]
        doubles = diagonal[self.n_singles:].reshape(self.doubles_shape)
        singles[:] = -np.diagonal(M_ij[kshift])
        kconserv = self.khelper.kconserv
        momenta = np.arange(self.nkpts)
        # Stream one virtual-k slab; broadcast over both occupied orbitals
        # and all first-hole momenta instead of looping over each k pair.
        for ka in range(self.nkpts):
            kj = kconserv[kshift, momenta, ka]
            doubles[ka] = (
                e_occ[:, None, :, None] + e_occ[kj][:, None, None, :])
            doubles[ka] -= e_vir[ka][None, :, None, None]
        np.negative(doubles, out=doubles)

        if self.frozen is not None or any(
                coeff.shape[1] != self.nmo for coeff in self.mo_coeff):
            singles[:], doubles[:] = self.mask_frozen_ip(
                singles, doubles, kshift, const=LARGE_DENOM)
        log.timer_debug1('Completed ip_diag calculation')
        return diagonal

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
        self.method = method = check_implemented(self.method)
        nkpts, nocc, nvir = self.nkpts, self.nocc, self.nvir
        kconserv = self.khelper.kconserv
        n_singles = self.n_singles
        e_occ, e_vir = self.e_occ, self.e_vir
        madelung = None
        if method in ('adc(2)-x', 'adc(3)') and self.exxdiv is not None:
            madelung = tools.madelung(self.cell, self.kpts)

        if M_ij is None:
            M_ij = self.get_imds(eris=eris)

        # Calculate sigma vector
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

            r1 = r[:n_singles]
            r2 = r[n_singles:].reshape(nkpts, nkpts, nvir, nocc, nocc)
            # Accumulate the doubles directly into the outgoing sigma vector.
            sigma = np.zeros(r.size, dtype=np.result_type(M_ij, r, complex))
            s1 = sigma[:n_singles]
            np.matmul(M_ij[kshift], r1, out=s1)
            s2 = sigma[n_singles:].reshape(r2.shape)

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
                                eris_ovvv = eris.ovvv[:]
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
                                a = 0
                                for p in range(0, nocc, chunk_size):

                                    eris_ovvv = _ChemistsERIs.ovvv_df(
                                        eris.Lov[ki, kc],
                                        eris.Lvv[ka, kb],
                                        p,
                                        chunk_size).reshape(
                                        -1, nvir, nvir, nvir) / nkpts
                                    k = eris_ovvv.shape[0]
                                    temp = (einsum(
                                        'i,icab->cba',
                                        r1[a:a + k], eris_ovvv.conj()))
                                    del eris_ovvv
                                    a += k
                            else:
                                eris_ovvv = eris.ovvv[:]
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
                    T2[ka, kj] += t2_1_t[:, orb - nocc, :, :].conj()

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
                        T2[ka, kj] += t2_2_t[:, orb - nocc, :, :].conj()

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

                for kk in range(nkpts):
                    for kc in range(nkpts):
                        ki = self.khelper.kconserv[kshift, kk, kc]

                        T1 += 0.5 * einsum(
                            'kic,kc->i',
                            t2_1[kk, ki, kc][:, :, :, orb - nocc], t1_2[kk])
                        T1 -= 0.5 * einsum(
                            'ikc,kc->i',
                            t2_1[ki, kk, kc][:, :, :, orb - nocc], t1_2[kk])
                        T1 += 0.5 * einsum(
                            'kic,kc->i',
                            t2_1[kk, ki, kc][:, :, :, orb - nocc], t1_2[kk])

            del t2_2
        del t2_1

        # Combine direct and hole-exchanged doubles before flattening.
        for ki in range(nkpts):
            for kj in range(nkpts):
                ka = self.khelper.kconserv[kj, kshift, ki]
                T2[ka, kj] += T2[ka, kj] - T2[ka, ki].transpose(0, 2, 1)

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

        n_singles = nocc
        n_doubles = nkpts * nkpts * nvir * nocc * nocc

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

        L2 = L2.reshape(nkpts, nkpts, nvir, nocc, nocc)
        R2 = R2.reshape(nkpts, nkpts, nvir, nocc, nocc)

        # Occupied-occupied density block.
        # 000
        for ki in range(nkpts):
            rdm1[ki][:nocc, :nocc] += 2 * einsum('ij,m,m->ij', kd_oc, L1, R1)
        rdm1[kshift][:nocc, :nocc] -= einsum('i,j->ij', L1, R1)
        # 101
        for ki in range(nkpts):
            for ka in range(nkpts):
                kj = kconserv[ka, ki, kshift]
                for kl in range(nkpts):
                    rdm1[kl][:nocc, :nocc] += 4 * einsum(
                        'aij,aij,IJ->IJ',
                        L2[ka][ki], R2[ka][ki], kd_oc)
                    rdm1[kl][:nocc, :nocc] -= 2 * einsum(
                        'aij,aji,IJ->IJ',
                        L2[ka][ki], R2[ka][kj], kd_oc)

                rdm1[kj][:nocc, :nocc] -= 2 * einsum(
                    'aJi,aIi->IJ',
                    L2[ka][kj], R2[ka][kj])
                rdm1[kj][:nocc, :nocc] += einsum(
                    'aJi,aiI->IJ',
                    L2[ka][kj], R2[ka][ki])
                rdm1[kj][:nocc, :nocc] += einsum(
                    'aiJ,aIi->IJ',
                    L2[ka][ki], R2[ka][kj])
                rdm1[kj][:nocc, :nocc] -= 2 * einsum(
                    'aiJ,aiI->IJ',
                    L2[ka][ki], R2[ka][ki])
        # 020
        for kj in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[kshift, ka, kj]
                ki = kshift
                rdm1[ki][:nocc, :nocc] += einsum(
                    'J,i,Ijab,ijab->IJ',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
                rdm1[ki][:nocc, :nocc] -= 1 / 2 * einsum(
                    'J,i,Ijab,ijba->IJ',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())
                rdm1[ki][:nocc, :nocc] += einsum(
                    'i,I,ijab,Jjab->IJ',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj())
                rdm1[ki][:nocc, :nocc] -= 1 / 2 * einsum(
                    'i,I,ijab,Jjba->IJ',
                    L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj())

                rdm1[kj][:nocc, :nocc] += 2 * einsum(
                    'i,j,Iiab,Jjab->IJ',
                    L1, R1, t1_oovv[kj][ki][ka], t1_oovv[kj][ki][ka].conj())
                rdm1[kj][:nocc, :nocc] -= einsum(
                    'i,j,Iiab,Jjba->IJ',
                    L1, R1, t1_oovv[kj][ki][ka], t1_oovv[kj][ki][kb].conj())
                for ki in range(nkpts):
                    kb = kconserv[ki, ka, kj]
                    rdm1[ki][:nocc, :nocc] -= 4 * einsum(
                        'i,i,Ijab,Jjab->IJ',
                        L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][ka].conj()
                    )
                    rdm1[ki][:nocc, :nocc] += 2 * einsum(
                        'i,i,Ijab,Jjba->IJ',
                        L1, R1, t1_oovv[ki][kj][ka], t1_oovv[ki][kj][kb].conj()
                    )
        # Virtual-virtual density block.
        # 101
        for ki in range(nkpts):
            for ka in range(nkpts):
                kj = kconserv[ka, ki, kshift]
                rdm1[ka][nocc:, nocc:] += 2 * einsum(
                    'Aij,Bij->AB',
                    L2[ka][ki], R2[ka][ki])
                rdm1[ka][nocc:, nocc:] -= einsum(
                    'Aij,Bji->AB',
                    L2[ka][ki], R2[ka][kj])

        # 020
        for kk in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[kshift, ka, kk]
                ki = kshift
                rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                    'i,j,ikBa,jkAa->AB',
                    L1, R1, t1_oovv[ki][kk][ka], t1_oovv[ki][kk][ka].conj())
                rdm1[ka][nocc:, nocc:] += einsum(
                    'i,j,ikBa,jkaA->AB',
                    L1, R1, t1_oovv[ki][kk][ka], t1_oovv[ki][kk][kb].conj())
                rdm1[ka][nocc:, nocc:] += einsum(
                    'i,j,ikaB,jkAa->AB',
                    L1, R1, t1_oovv[ki][kk][kb], t1_oovv[ki][kk][ka].conj())
                rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                    'i,j,ikaB,jkaA->AB',
                    L1, R1, t1_oovv[ki][kk][kb], t1_oovv[ki][kk][kb].conj())

                for kj in range(nkpts):
                    kb = kconserv[kj, ka, kk]
                    rdm1[ka][nocc:, nocc:] += 4 * einsum(
                        'i,i,jkBa,jkAa->AB',
                        L1, R1, t1_oovv[kj][kk][ka], t1_oovv[kj][kk][ka].conj()
                    )
                    rdm1[ka][nocc:, nocc:] -= 2 * einsum(
                        'i,i,jkBa,jkaA->AB',
                        L1, R1, t1_oovv[kj][kk][ka], t1_oovv[kj][kk][kb].conj()
                    )

        # Occupied-virtual density block.
        for ki in range(nkpts):
            for kj in range(nkpts):
                kb = kshift
                ka = kconserv[ki, kb, kj]
                rdm1[kb][:nocc, nocc:] += einsum(
                    'aij,I,ijAa->IA',
                    L2[ka][ki], R1, t1_oovv[ki][kj][kb])
                rdm1[kb][:nocc, nocc:] -= 2 * einsum(
                    'aij,I,ijaA->IA',
                    L2[ka][ki], R1, t1_oovv[ki][kj][ka])
        for ka in range(nkpts):
            ki = kshift
            kj = kconserv[ka, ki, kshift]
            for kl in range(nkpts):
                km = kl
                rdm1[kl][:nocc, nocc:] -= 2 * einsum(
                    'aij,i,IjAa->IA',
                    L2[ka][ki], R1, t1_oovv[kl][kj][km])
                rdm1[kl][:nocc, nocc:] += 1 * einsum(
                    'aij,i,IjaA->IA',
                    L2[ka][ki], R1, t1_oovv[kl][kj][ka])
                rdm1[kl][:nocc, nocc:] += 4 * einsum(
                    'aij,j,IiAa->IA',
                    L2[ka][kj], R1, t1_oovv[kl][kj][km])
                rdm1[kl][:nocc, nocc:] -= 2 * einsum(
                    'aij,j,IiaA->IA',
                    L2[ka][kj], R1, t1_oovv[kl][kj][ka])
        for ka in range(nkpts):
            ki = kshift
            rdm1[ka][:nocc, nocc:] += 2 * einsum('i,AIi->IA', L1, R2[ka][ka])
            rdm1[ka][:nocc, nocc:] -= einsum('i,AiI->IA', L1, R2[ka][ki])

        # Virtual-occupied density block.
        for ki in range(nkpts):
            rdm1[ki][nocc:, :nocc] = rdm1[ki][:nocc, nocc:].conj().T

        if self.approx_trans_moments is False or self.method == "adc(3)":
            ki = kshift
            # Occupied-virtual density block.
            rdm1[ki][:nocc, nocc:] -= einsum('i,I,iA->IA', L1, R1, t2_ov[ki])
            for ki in range(nkpts):
                rdm1[ki][:nocc, nocc:] += 2 * einsum(
                    'i,i,IA->IA',
                    L1, R1, t2_ov[ki])
                # Virtual-occupied density block.
                rdm1[ki][nocc:, :nocc] = rdm1[ki][:nocc, nocc:].conj().T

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
            >>> excitation_results = mykradcip.kernel(1, kptlist=[0])
            >>> ket = mykradcip.renormalize_eigenvectors(
            ...     0, mykradcip.U[0].T.copy(), 1)
            >>> density = mykradcip.make_rdm1_eigenvectors(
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

        # Gather momentum partners of the ground-state doubles for exchange.
        t1_oovv_sjb = np.zeros_like(t1_oovv[0])
        t1_oovv_isb = np.zeros_like(t1_oovv[0])
        t1_oovv_sja = t1_oovv[kshift]
        t1_oovv_isa = t1_oovv[:, kshift, :, :, :, :]
        t1_oovv_ijs = t1_oovv[:, :, kshift, :, :, :]

        kj, ka = np.indices((nkpts, nkpts))
        kb = self.khelper.kconserv[kshift, ka, kj]
        t1_oovv_sjb[kj, ka] = t1_oovv_sja[kj, kb]
        t1_oovv_isb[kj, ka] = t1_oovv_isa[kj, kb]

        n_singles = nocc
        n_doubles = nkpts * nkpts * nvir * nocc * nocc
        occ_list = range(nocc)
        s1 = 0
        f1 = n_singles
        s2 = f1
        f2 = s2 + n_doubles

        rdm1 = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)

        L1 = L[s1:f1]
        L2 = L[s2:f2]
        R1 = R[s1:f1]
        R2 = R[s2:f2]

        L2 = L2.reshape(nkpts, nkpts, nvir, nocc, nocc)
        R2 = R2.reshape(nkpts, nkpts, nvir, nocc, nocc)
        R2_aji = np.zeros_like(R2)
        L2_aji = np.zeros_like(L2)
        L2_jia = np.zeros_like(L2)

        # Align the exchanged holes of the left and right IP vectors.
        ka, ki = np.indices((nkpts, nkpts))
        kj = kconserv_s[ki, ka]
        R2_aji[ka, ki] = R2[ka, kj]
        L2_aji[ka, ki] = L2[ka, kj]
        L2_asj = L2[:, kshift, :, :, :]

        kconserv_s = kconserv[:, kshift, :]
        kj, ki = np.indices((nkpts, nkpts))
        ka = kconserv_s[ki, kj]
        L2_jia[kj, ki] = L2[ka, ki]

        # Occupied-occupied density block.
        # 000
        rdm1[:, occ_list, occ_list] += 2 * einsum('m,m->', L1, R1)
        rdm1[kshift, :nocc, :nocc] -= einsum('i,j->ij', L1, R1)
        # 101
        rdm1[:, occ_list, occ_list] += 4 * einsum('kKaij,kKaij->', L2, R2)
        rdm1[:, occ_list, occ_list] -= 2 * einsum('kKaij,kKaji->', L2, R2_aji)
        rdm1[:, :nocc, :nocc] -= 2 * einsum('kKaJi,kKaIi->KIJ', L2, R2)
        rdm1[:, :nocc, :nocc] += einsum('kKaJi,kKaiI->KIJ', L2, R2_aji)
        rdm1[:, :nocc, :nocc] += einsum('kKaiJ,kKaIi->KIJ', L2_aji, R2)
        rdm1[:, :nocc, :nocc] -= 2 * einsum('kKaiJ,kKaiI->KIJ', L2_aji, R2_aji)
        # 020
        rdm1[kshift, :nocc, :nocc] += einsum(
            'J,i,kKIjab,kKijab->IJ',
            L1, R1, t1_oovv_sja, t1_oovv_sja.conj())
        rdm1[kshift, :nocc, :nocc] -= 1 / 2 * einsum(
            'J,i,kKIjab,kKijba->IJ',
            L1, R1, t1_oovv_sja, t1_oovv_sjb.conj())
        rdm1[kshift, :nocc, :nocc] += einsum(
            'i,I,kKijab,kKJjab->IJ',
            L1, R1, t1_oovv_sja, t1_oovv_sja.conj())
        rdm1[kshift, :nocc, :nocc] -= 1 / 2 * einsum(
            'i,I,kKijab,kKJjba->IJ',
            L1, R1, t1_oovv_sja, t1_oovv_sjb.conj())
        rdm1[:, :nocc, :nocc] += 2 * einsum(
            'i,j,KkIiab,KkJjab->KIJ',
            L1, R1, t1_oovv_isa, t1_oovv_isa.conj())
        rdm1[:, :nocc, :nocc] -= einsum(
            'i,j,KkIiab,KkJjba->KIJ',
            L1, R1, t1_oovv_isa, t1_oovv_isb.conj())

        # Virtual-virtual density block.
        # 101
        rdm1[:, nocc:, nocc:] += 2 * einsum('KkAij,KkBij->KAB', L2, R2)
        rdm1[:, nocc:, nocc:] -= einsum('KkAij,KkBji->KAB', L2, R2_aji)
        # 020
        rdm1[:, nocc:, nocc:] -= 2 * einsum(
            'i,m,kKijBa,kKmjAa->KAB',
            L1, R1, t1_oovv_sja, t1_oovv_sja.conj())
        rdm1[:, nocc:, nocc:] += einsum(
            'i,m,kKijBa,kKmjaA->KAB',
            L1, R1, t1_oovv_sja, t1_oovv_sjb.conj())
        rdm1[:, nocc:, nocc:] += einsum(
            'i,m,kKijaB,kKmjAa->KAB',
            L1, R1, t1_oovv_sjb, t1_oovv_sja.conj())
        rdm1[:, nocc:, nocc:] -= 2 * einsum(
            'i,m,kKijaB,kKmjaA->KAB',
            L1, R1, t1_oovv_sjb, t1_oovv_sjb.conj())

        # Occupied-virtual density block.
        rdm1[kshift, :nocc, nocc:] += einsum(
            'kKaij,I,KkijAa->IA',
            L2_jia, R1, t1_oovv_ijs)
        rdm1[:, :nocc, nocc:] += 2 * einsum('i,KKAIi->KIA', L1, R2)
        rdm1[:, :nocc, nocc:] -= einsum(
            'i,KAiI->KIA',
            L1, R2[:, kshift, :, :, :])

        del (t1_oovv_sjb)
        del (t1_oovv_sja)
        del (t1_oovv_isa)
        del (t1_oovv_ijs)
        del (t1_oovv_isb)
        del (R2_aji)
        del (L2_aji)

        kj, ka = np.indices((nkpts, nkpts))
        idx0 = np.arange(nkpts)[:, None]
        # The state-specific density adds the reference occupation and weight.
        LR = np.dot(L1, R1)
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
                'KkIjab,KkJjab->IJ',
                t1_oovv_np, t1_oovv_np.conj())
            oo[ki] += 2 * einsum(
                'KkIjab,KkJjba->IJ',
                t1_oovv_np, t1_oovv_ijb.conj())
            # Virtual-virtual density block.
            vv += 4 * einsum(
                'kKijBa,kKijAa->KAB',
                t1_oovv_np, t1_oovv_np.conj())
            vv -= 2 * einsum(
                'kKijBa,kKijaA->KAB',
                t1_oovv_np, t1_oovv_ijb.conj())
            # Occupied-virtual density block.
            ov[ki] -= 2 * einsum(
                'kaij,i,kIjAa->IA',
                L2_asj, R1, t1_oovv_np[:, ki])
            ov[ki] += 1 * einsum('kaij,i,kkIjaA->IA', L2_asj, R1, t1_oovv_np)
            ov[ki] += 4 * einsum(
                'kkaij,j,kIiAa->IA',
                L2, R1, t1_oovv_np[:, ki])
            ov[ki] -= 2 * einsum('kkaij,j,kkIiaA->IA', L2, R1, t1_oovv_np)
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
        del (L2_asj)
        # Occupied-virtual density block.
        rdm1[kshift, :nocc, nocc:] -= 2 * einsum(
            'kKaij,I,KkijaA->IA',
            L2_jia, R1, t1_oovv_ijs_b)
        del (L2_jia)
        del (t1_oovv_ijs_b)

        # Virtual-occupied density block.
        rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(0, 2, 1)

        if self.approx_trans_moments is False or self.method == "adc(3)":
            rdm1[kshift, :nocc, nocc:] -= einsum(
                'i,I,iA->IA',
                L1, R1, t2_ov[kshift])
            rdm1[:, :nocc, nocc:] += 2 * LR * t2_ov
            rdm1[:, nocc:, :nocc] = rdm1[:, :nocc, nocc:].conj().transpose(
                0, 2, 1)

        return rdm1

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
