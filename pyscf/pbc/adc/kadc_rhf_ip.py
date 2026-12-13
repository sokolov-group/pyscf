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

import numpy as np

from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc import tools
from pyscf.pbc.adc import kadc_rdm, kadc_rhf, kadc_rhf_ip_stream
from pyscf.pbc.adc.kadc_momentum import build_sigma_contraction, einsum
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import padding_k_idx


def get_imds(adc, eris=None, kshift=0):
    """Build the IP singles block M_ij for all k points.

    Prepare reference amplitudes first. Pass active MO integrals in
    eris to reuse them across the Hamiltonian and Davidson steps.
    The result has shape (nkpts, nocc, nocc) and retains the
    orbital-energy sign. kshift selects a block only in matvec and
    get_diag, so all requested momenta share this intermediate.

    Examples:
        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCIP
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcip = KRADCIP(kmf).run(0)
        >>> with mykradcip.ao2mo() as eris:
        ...     intermediate = mykradcip.get_imds(eris)
        >>> intermediate.shape
        (2, 1, 1)
    """
    if eris is None:
        eris = adc.ao2mo()
    M_ij = adc._get_adc0_ham()
    adc._get_adc2_ham(eris, M_ij)
    if adc.method == 'adc(3)':
        adc._get_adc3_ham(eris, M_ij)
    return M_ij


def _get_adc0_ham(adc):
    """Return diagonal occupied orbital energies for all k points."""
    blocks = np.zeros((adc.nkpts, adc.n_singles, adc.n_singles),
                      dtype=adc.padded_coeff.dtype)
    indices = np.arange(adc.n_singles)
    blocks[:, indices, indices] = adc.e_occ
    return blocks


# Matrix rows have the phase of an outgoing configuration. Conjugate
# contractions written in the opposite (incoming) orbital order.
def _get_adc2_ham(adc, eris, M=None):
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
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    eris_ovov = eris.ovov
    t2_1 = adc.t2[0]
    if M is None:
        M = np.zeros((adc.nkpts, adc.nocc, adc.nocc),
                     dtype=adc.padded_coeff.dtype)
    M_ij = M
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


def _get_adc3_ham(adc, eris, M=None):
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
    if M is None:
        M = np.zeros((adc.nkpts, adc.nocc, adc.nocc),
                     dtype=adc.padded_coeff.dtype)
    M_ij = M
    for ki in range(adc.nkpts):
        _add_second_order_amplitudes(adc, M_ij[ki], eris, ki)
        _add_mixed_pairs(adc, M_ij[ki], eris, ki)
        _add_density_terms(adc, M_ij[ki], eris, ki)
        _add_hole_ladder(adc, M_ij[ki], eris, ki)
    return M_ij


def _add_second_order_amplitudes(adc, M_ij, eris, ki):
    """Dress the hole block with second-order singles and doubles."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t1_2 = adc.t1[0]
    t2_2 = adc.t2[1]
    for kl in range(nkpts):
        kd = kconserv[kj, ki, kl]
        M_ij += 2. * einsum(
            'ld,ldji->ij',
            t1_2[kl], eris.ovoo[kl, kd, kj]).conj()
        M_ij -= einsum(
            'ld,jdli->ij',
            t1_2[kl], eris.ovoo[kj, kd, kl]).conj()

        kd = kconserv[ki, kj, kl]
        M_ij += 2. * einsum(
            'ld,ldij->ij',
            t1_2[kl].conj(), eris.ovoo[kl, kd, ki].conj()).conj()
        M_ij -= einsum(
            'ld,idlj->ij',
            t1_2[kl].conj(), eris.ovoo[ki, kd, kl].conj()).conj()

        for kd in range(nkpts):

            ke = kconserv[kj, kd, kl]
            t2_2_ild = t2_2[ki, kl, kd]
            M_ij += 0.5 * 0.5 * einsum(
                'ilde,jdle->ij',
                t2_2_ild, eris.ovov[kj, kd, kl]).conj()
            M_ij -= 0.5 * 0.5 * einsum(
                'ilde,jeld->ij',
                t2_2_ild, eris.ovov[kj, ke, kl]).conj()
            M_ij += 0.5 * einsum(
                'ilde,jdle->ij',
                t2_2_ild, eris.ovov[kj, kd, kl]).conj()
            del t2_2_ild

            t2_2_lid = t2_2[kl, ki, kd]
            M_ij -= 0.5 * 0.5 * einsum(
                'lide,jdle->ij',
                t2_2_lid, eris.ovov[kj, kd, kl]).conj()
            M_ij += 0.5 * 0.5 * einsum(
                'lide,jeld->ij',
                t2_2_lid, eris.ovov[kj, ke, kl]).conj()

            t2_2_jld = t2_2[kj, kl, kd]
            M_ij += 0.5 * 0.5 * einsum(
                'jlde,leid->ij',
                t2_2_jld.conj(), eris.ovov[kl, ke, ki].conj()).conj()
            M_ij -= 0.5 * 0.5 * einsum(
                'jlde,ield->ij',
                t2_2_jld.conj(), eris.ovov[ki, ke, kl].conj()).conj()
            M_ij += 0.5 * einsum(
                'jlde,leid->ij',
                t2_2_jld.conj(), eris.ovov[kl, ke, ki].conj()).conj()

            t2_2_ljd = t2_2[kl, kj, kd]
            M_ij -= 0.5 * 0.5 * einsum(
                'ljde,leid->ij',
                t2_2_ljd.conj(), eris.ovov[kl, ke, ki].conj()).conj()
            M_ij += 0.5 * 0.5 * einsum(
                'ljde,ield->ij',
                t2_2_ljd.conj(), eris.ovov[ki, ke, kl].conj()).conj()


def _add_mixed_pairs(adc, M_ij, eris, ki):
    """Contract mixed hole-particle pairs with ovvo and oovv."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t2_1 = adc.t2[0]
    for km, ke, kd in kpts_helper.loop_kkk(nkpts):

        kl = kconserv[kd, km, ke]
        kf = kconserv[kj, kd, kl]
        pair_mejf = einsum(
            'lmde,jldf->mejf',
            t2_1[kl, km, kd].conj(), t2_1[kj, kl, kd])
        M_ij -= 0.5 * 2 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij -= 0.5 * 2 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij += 0.5 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        M_ij += 0.5 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())

        pair_mejf = einsum(
            'mlde,ljdf->mejf',
            t2_1[km, kl, kd].conj(), t2_1[kl, kj, kd])
        M_ij -= 0.5 * 2 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij += 0.5 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        M_ij -= 0.5 * 2 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij += 0.5 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())
        del pair_mejf

        pair_mejf = einsum(
            'lmde,ljdf->mejf',
            t2_1[kl, km, kd].conj(), t2_1[kl, kj, kd])
        M_ij += 0.5 * 4 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij += 0.5 * 4 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        del pair_mejf

        pair_mejf = einsum(
            'mlde,jldf->mejf',
            t2_1[km, kl, kd].conj(), t2_1[kj, kl, kd])
        M_ij += 0.5 * einsum(
            'mejf,ifem->ij',
            pair_mejf, eris.ovvo[ki, kf, ke])
        M_ij += 0.5 * einsum(
            'meif,jfem->ij',
            pair_mejf.conj(), eris.ovvo[kj, kf, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'meif,jmef->ij',
            pair_mejf.conj(), eris.oovv[kj, km, ke].conj())
        M_ij -= 0.5 * 2 * einsum(
            'mejf,imef->ij',
            pair_mejf, eris.oovv[ki, km, ke])
        del pair_mejf


def _add_density_terms(adc, M_ij, eris, ki):
    """Trace doubles pairs into occupied and virtual densities."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t2_1 = adc.t2[0]
    for km, ke, kd in kpts_helper.loop_kkk(nkpts):

        kl = kconserv[kd, km, ke]
        kf = kconserv[kl, kd, km]
        density_fe = einsum(
            'lmdf,lmde->fe',
            t2_1[kl, km, kd], t2_1[kl, km, kd].conj())
        M_ij += 3.0 * einsum(
            'fe,jief->ij',
            density_fe, eris.oovv[kj, ki, ke]).conj()
        M_ij -= 1.5 * einsum(
            'fe,jfei->ij',
            density_fe, eris.ovvo[kj, kf, ke]).conj()
        M_ij += einsum(
            'ef,jief->ij',
            density_fe.T, eris.oovv[kj, ki, ke]).conj()
        M_ij -= 0.5 * einsum(
            'ef,jfei->ij',
            density_fe.T, eris.ovvo[kj, kf, ke]).conj()
        del density_fe

        density_fe = einsum(
            'lmdf,mlde->fe',
            t2_1[kl, km, kd], t2_1[km, kl, kd].conj())
        M_ij -= 1.0 * einsum(
            'fe,jief->ij',
            density_fe, eris.oovv[kj, ki, ke]).conj()
        M_ij -= 1.0 * einsum(
            'ef,jief->ij',
            density_fe.T, eris.oovv[kj, ki, ke]).conj()
        M_ij += 0.5 * einsum(
            'fe,jfei->ij',
            density_fe, eris.ovvo[kj, kf, ke]).conj()
        M_ij += 0.5 * einsum(
            'ef,jfei->ij',
            density_fe.T, eris.ovvo[kj, kf, ke]).conj()
        del density_fe

        kl = kconserv[kd, km, ke]
        kn = kconserv[kd, kl, ke]
        density_nm = einsum(
            'lnde,lmde->nm',
            t2_1[kl, kn, kd], t2_1[kl, km, kd].conj())
        M_ij -= 3.0 * einsum(
            'nm,jinm->ij',
            density_nm, eris.oooo[kj, ki, kn]).conj()
        M_ij -= 1.0 * einsum(
            'mn,jinm->ij',
            density_nm.T, eris.oooo[kj, ki, kn]).conj()
        M_ij += 1.5 * einsum(
            'nm,jmni->ij',
            density_nm, eris.oooo[kj, km, kn]).conj()
        M_ij += 0.5 * einsum(
            'mn,jmni->ij',
            density_nm.T, eris.oooo[kj, km, kn]).conj()
        del density_nm

        density_nm = einsum(
            'lnde,mlde->nm',
            t2_1[kl, kn, kd], t2_1[km, kl, kd].conj())
        M_ij += 1.0 * einsum(
            'nm,jinm->ij',
            density_nm, eris.oooo[kj, ki, kn]).conj()
        M_ij -= 0.5 * einsum(
            'nm,jmni->ij',
            density_nm, eris.oooo[kj, km, kn]).conj()
        M_ij -= 0.5 * einsum(
            'mn,jmni->ij',
            density_nm.T, eris.oooo[kj, km, kn]).conj()
        M_ij += 1.0 * einsum(
            'mn,jinm->ij',
            density_nm.T, eris.oooo[kj, ki, kn]).conj()
        del density_nm


def _add_hole_ladder(adc, M_ij, eris, ki):
    """Close the four-hole intermediates with oooo integrals."""
    nkpts = adc.nkpts
    kconserv = adc.khelper.kconserv
    kj = ki
    t2_1 = adc.t2[0]
    for km, ke, kd in kpts_helper.loop_kkk(nkpts):
        kl = kconserv[kd, km, ke]
        kn = kconserv[kd, ki, ke]
        pair_inlm = einsum(
            'inde,lmde->inlm',
            t2_1[ki, kn, kd].conj(), t2_1[kl, km, kd])
        M_ij += 0.5 * 1.25 * einsum(
            'inlm,jlnm->ij',
            pair_inlm, eris.oooo[kj, kl, kn].conj())
        M_ij -= 0.5 * 0.25 * einsum(
            'inlm,jmnl->ij',
            pair_inlm, eris.oooo[kj, km, kn].conj())

        M_ij += 0.5 * 1.25 * einsum(
            'jnlm,ilnm->ij',
            pair_inlm.conj(), eris.oooo[ki, kl, kn])
        M_ij -= 0.5 * 0.25 * einsum(
            'jnlm,imnl->ij',
            pair_inlm.conj(), eris.oooo[ki, km, kn])
        del pair_inlm

        pair_inlm = einsum(
            'nide,mlde->inlm',
            t2_1[kn, ki, kd].conj(), t2_1[km, kl, kd])
        M_ij += 0.5 * 0.25 * einsum(
            'inlm,jlnm->ij',
            pair_inlm, eris.oooo[kj, kl, kn].conj())
        M_ij -= 0.5 * 0.25 * einsum(
            'inlm,jmnl->ij',
            pair_inlm, eris.oooo[kj, km, kn].conj())
        M_ij += 0.5 * 0.25 * einsum(
            'jnlm,ilnm->ij',
            pair_inlm.conj(), eris.oooo[ki, kl, kn])
        M_ij -= 0.5 * 0.25 * einsum(
            'jnlm,imnl->ij',
            pair_inlm.conj(), eris.oooo[ki, km, kn])

        pair_inml = einsum(
            'inde,mlde->inml',
            t2_1[ki, kn, kd].conj(), t2_1[km, kl, kd])
        M_ij -= 0.5 * 0.5 * einsum(
            'inml,jlnm->ij',
            pair_inml, eris.oooo[kj, kl, kn].conj())
        M_ij += 0.5 * 0.25 * einsum(
            'inml,jmnl->ij',
            pair_inml, eris.oooo[kj, km, kn].conj())

        M_ij -= 0.5 * 0.5 * einsum(
            'jnml,ilnm->ij',
            pair_inml.conj(), eris.oooo[ki, kl, kn])
        M_ij += 0.5 * 0.25 * einsum(
            'jnml,imnl->ij',
            pair_inml.conj(), eris.oooo[ki, km, kn])
        del pair_inml

        pair_inml = einsum(
            'nide,lmde->inml',
            t2_1[kn, ki, kd].conj(), t2_1[kl, km, kd])
        M_ij += 0.5 * 0.25 * einsum(
            'inml,jmnl->ij',
            pair_inml, eris.oooo[kj, km, kn].conj())
        M_ij += 0.5 * 0.25 * einsum(
            'jnml,imnl->ij',
            pair_inml.conj(), eris.oooo[ki, km, kn])
        del pair_inml


def get_diag(adc, kshift, imds=None, eris=None):
    """Build the Davidson diagonal in 1h and 2h1p order.

    Select M_ij at kshift from get_imds(). The doubles use orbital
    energy differences with kj fixed by momentum conservation.
    Exclude padded configurations from low-energy initial guesses.
    """
    if imds is None:
        imds = adc.get_imds(eris=eris)
    e_occ, e_vir = adc.e_occ, adc.e_vir
    dtype = np.result_type(imds, e_occ, e_vir)
    diagonal = np.empty(adc.vector_size(), dtype=dtype)
    singles = diagonal[:adc.n_singles]
    doubles = diagonal[adc.n_singles:].reshape(adc.doubles_shape)
    singles[:] = -np.diagonal(imds[kshift])
    # At fixed ka, kj runs over partners of all ki.
    partners = adc.khelper.kconserv[kshift]
    for ka in range(adc.nkpts):
        kj = partners[:, ka]
        doubles[ka] = (e_occ[:, None, :, None]
                       + e_occ[kj, None, None, :])
        doubles[ka] -= e_vir[ka, None, :, None, None]
    np.negative(doubles, out=doubles)
    if adc.frozen is not None or any(
            coeff.shape[1] != adc.nmo for coeff in adc.mo_coeff):
        singles[:], doubles[:] = adc._mask_frozen(
            singles, doubles, kshift, const=LARGE_DENOM)
    return diagonal


def _mask_frozen(adc, singles, doubles, kshift, const=0.0):
    """Fill padded 1h and 2h1p entries with const at kshift."""
    occupied, virtual = padding_k_idx(adc)
    active_singles = np.full_like(singles, const)
    active_doubles = np.full_like(doubles, const)
    active_singles[occupied[kshift]] = singles[occupied[kshift]]
    partners = adc.khelper.kconserv[kshift]
    for ka, ki in np.ndindex(adc.nkpts, adc.nkpts):
        kj = partners[ki, ka]
        idx = np.ix_([ka], [ki], virtual[ka],
                     occupied[ki], occupied[kj])
        active_doubles[idx] = doubles[idx]
    return active_singles, active_doubles


def matvec(adc, kshift, imds=None, eris=None):
    """Bind the singles matrix, integrals and finite-size correction.

    Trial vectors pack 1h and 2h1p configurations in C order.
    Select the streaming implementation if the smallest batch exceeds
    the memory budget.

    Args:
        kshift (int): IP orbital momentum.
        imds (ndarray, optional): All singles blocks from get_imds().
        eris: Integral owner kept alive while the action is in use.

    Returns:
        callable: Apply the IP Hamiltonian to a packed trial vector.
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
            sigma2 += madelung * r2
        # Removal poles have the opposite sign to ionization energies.
        result *= -1
        log.timer_debug1('completed sigma vector calculation', *start)
        return result

    return sigma


def _apply_adc2_terms(context, kj, kk, r1, r2, sigma1, sigma2):
    """Couple a hole to two holes and one particle.

    Args:
        context (MomentumContractions): Integrals, energies and mesh maps.
        kj, kk (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nocc.
        r2 (ndarray): Trial doubles (nkpts, nkpts, nvir, nocc, nocc).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Initialize each selected doubles row exactly once.
    """
    contract = context.contract_batch
    ka = context.kconserv[kk, context.kshift, kj]
    direct = context.gather('ovoo', (kj, ka, kk))
    exchange = context.gather('ovoo', (kk, ka, kj)).swapaxes(1, 3)
    sigma1 += contract(
        'tjaki,tajk->i', (2 * direct - exchange).conj(), r2[ka, kj])
    e_occ, e_vir = context.data['eo'], context.data['ev']
    energy_gap = (e_occ[kj, None, :, None] + e_occ[kk, None, None, :]
            - e_vir[ka, :, None, None])
    sigma2[ka, kj] = energy_gap * r2[ka, kj] + contract(
        'tjaki,i->tajk', direct, r1)


def _apply_doubles_interaction(context, kj, kk, kh, r2, sigma2):
    """First-order doubles interaction shared by IP-ADC(2)-x and IP-ADC(3).

    Args:
        context (MomentumContractions): Integrals, energies and mesh maps.
        kj, kk, kh (ndarray): Equal-length vectors of free mesh indices.
        r2 (ndarray): Trial doubles (nkpts, nkpts, nvir, nocc, nocc).
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Sum repeated rows over the internal momentum.
    """
    contract, conserve = context.contract_batch, context.kconserv
    ka = conserve[kk, context.kshift, kj]
    ki = conserve[kj, kh, kk]
    block = -0.5 * contract(
        'tkijh,tahi->tajk',
        context.gather('oooo', (kk, ki, kj)), r2[ka, kh])
    block -= 0.5 * contract(
        'tkhji,taih->tajk',
        context.gather('oooo', (kk, kh, kj)), r2[ka, ki])
    # The two equivalent internal-hole sums have identical dummy indices.
    kb = conserve[ka, kk, kh]
    block += contract(
        'tkhba,tbjh->tajk',
        context.gather('oovv', (kk, kh, kb)), r2[kb, kj])
    kb = conserve[ka, kj, kh]
    block += contract(
        'tjhba,tbhk->tajk',
        context.gather('oovv', (kj, kh, kb)), r2[kb, kh])
    ovvo = context.gather('ovvo', (kj, ka, kb))
    block += contract('tjabh,tbkh->tajk', ovvo, r2[kb, kk])
    block -= 2 * contract('tjabh,tbhk->tajk', ovvo, r2[kb, kh])
    np.add.at(sigma2, (ka, kj), block)


def _apply_third_order_coupling(context, kj, kk, kb,
                                r1, r2, sigma1, sigma2):
    """Second-order singles-doubles couplings for IP-ADC(3).

    Args:
        context (MomentumContractions): Integrals, energies and mesh maps.
        kj, kk, kb (ndarray): Equal-length vectors of free mesh indices.
        r1 (ndarray): Trial singles of length nocc.
        r2 (ndarray): Trial doubles (nkpts, nkpts, nvir, nocc, nocc).
        sigma1 (ndarray): Writable singles, accumulated in place.
        sigma2 (ndarray): Writable doubles with the same axes as r2.

    Returns:
        None: Add both directions of the dressed coupling.
    """
    contract, conserve = context.contract_batch, context.kconserv
    ka = conserve[kj, context.kshift, kk]
    kd = conserve[kj, kb, kk]
    ki = conserve[kd, ka, kb]
    direct = context.gather('t2_1', (kj, kk, kb))
    exchange = context.gather('t2_1', (kk, kj, kb)).swapaxes(1, 2)
    r2_diff = r2[ka, kj] - r2[ka, kk].swapaxes(2, 3)
    pair = contract('tjkbd,tajk->tabd', direct, r2[ka, kj])
    antisym = 0.25 * contract(
        'tjkbd,tajk->tabd', direct - exchange, r2_diff)
    ovvv = context.gather('ovvv', (ki, kd, ka))
    sigma1 += contract('tabd,tidab->i', pair + antisym, ovvv)
    sigma1 -= contract(
        'tabd,tibad->i', antisym, context.gather('ovvv', (ki, kb, ka)))
    virtual = contract('i,tidab->tdba', r1, ovvv.conj())
    block = contract('tdba,tjkbd->tajk', virtual, direct.conj())

    # The two occupied contractions coincide after interchanging j and k.
    kh = conserve[ka, kj, kb]
    ki = conserve[kk, kh, kb]
    t2_block = context.gather('t2_1', (kj, kh, ka))
    exchange = context.gather('t2_1', (kh, kj, ka)).swapaxes(1, 2)
    t2_diff = t2_block - exchange
    mixed = contract(
        'thjba,tajk->tbhk',
        context.gather('t2_1', (kh, kj, kb)), r2[ka, kj])
    mixed += contract('tjhab,tajk->tbhk', t2_diff, r2_diff)
    forward = contract('tjhab,tajk->tbhk', t2_diff, r2[ka, kj])
    forward += contract('tjhab,tajk->tbhk', t2_block, r2_diff)
    reverse = contract(
        'tjhba,takj->tbhk',
        context.gather('t2_1', (kj, kh, kb)), r2[ka, kk])
    sigma1 += contract(
        'tbhk,thbik->i', mixed + forward,
        context.gather('ovoo', (kh, kb, ki)))
    sigma1 -= contract(
        'tbhk,tibhk->i', mixed + reverse,
        context.gather('ovoo', (ki, kb, kh)))

    # Reverse coupling. Here the third free momentum is an occupied line.
    kh = kb
    kb = conserve[kj, ka, kh]
    ki = conserve[kk, kh, kb]
    left = contract(
        'i,thbik->tkbh', r1, context.gather('ovoo', (kh, kb, ki)).conj())
    right = contract(
        'i,tibhk->tkbh', r1, context.gather('ovoo', (ki, kb, kh)).conj())
    t2_block = context.gather('t2_1', (kh, kj, kb))
    block += contract('tkbh,thjba->tajk', left - right, t2_block.conj())
    t2_diff = (context.gather('t2_1', (kj, kh, ka))
            - context.gather('t2_1', (kh, kj, ka)).swapaxes(1, 2))
    block += contract('tkbh,tjhab->tajk', left, t2_diff.conj())
    kb = conserve[kk, ka, kh]
    ki = conserve[kj, kh, kb]
    right = contract(
        'i,tibhj->tjbh', r1, context.gather('ovoo', (ki, kb, kh)).conj())
    t2_block = context.gather('t2_1', (kk, kh, kb))
    block -= contract('tjbh,tkhba->tajk', right, t2_block.conj())
    np.add.at(sigma2, (ka, kj), block)


def _metric_overlap(adc, kshift, left, right):
    """Overlap IP vectors with exchange of both holes and momenta."""
    split = adc.n_singles
    overlap = np.vdot(left[:split], right[:split])
    bra = left[split:].reshape(adc.doubles_shape)
    ket = right[split:].reshape(adc.doubles_shape)
    partners = adc.khelper.kconserv[kshift]
    for ka, ki in np.ndindex(bra.shape[:2]):
        kj = partners[ki, ka]
        block = bra[ka, ki]
        exchanged = ket[ka, kj].swapaxes(1, 2)
        overlap += 2 * np.vdot(block, ket[ka, ki])
        overlap -= np.vdot(block, exchanged)
    return overlap


def get_properties(adc, kshift, U, nroots=None, *, energies=None):
    """Project normalized IP roots onto transition orbitals.

    Args:
        kshift (int): Momentum of the removed electron.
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
    r"""Assemble the IP transition matrix for every active MO.

    Each row is the effective annihilation-operator vector for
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
        >>> from pyscf.pbc.adc import KRADCIP
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcip = KRADCIP(kmf).run(0)
        >>> mykradcip.get_trans_moments(0).shape
        (2, 5)
    """
    nmo = adc.nmo
    # Fill rows directly to avoid duplicating a full transition matrix.
    moments = np.empty((nmo, adc.vector_size()), dtype=complex)
    for orb in range(nmo):
        moments[orb] = adc.get_trans_moments_orbital(orb, kshift)
    return moments


def get_trans_moments_orbital(adc, orb, kshift):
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
        >>> from pyscf.pbc.adc import KRADCIP
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcip = KRADCIP(kmf).run(0)
        >>> mykradcip.get_trans_moments_orbital(0, 0).shape
        (5,)
    """
    nkpts, nocc = adc.nkpts, adc.nocc
    t2_1 = adc.t2[0]
    # ADC(3) and full ADC(2)-x transitions include second-order doubles.
    orders = 2 if adc._needs_t2_2 else 1
    T1 = np.zeros(adc.singles_shape, dtype=np.complex128)
    T2 = np.zeros(adc.doubles_shape, dtype=np.complex128)

    # Build the leading one-hole transition amplitudes.
    if orb < nocc:
        T1[orb] = 1.0
        for kk in range(nkpts):
            for kc in range(nkpts):
                kd = adc.khelper.kconserv[kk, kc, kshift]
                ki = adc.khelper.kconserv[kc, kk, kd]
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
        if not adc.approx_trans_moments or adc.method == 'adc(3)':
            t1_2 = adc.t1[0]
            T1 += t1_2[kshift][:, (orb - nocc)]

        for ki in range(nkpts):
            for kj in range(nkpts):
                ka = adc.khelper.kconserv[kj, kshift, ki]
                for doubles in adc.t2[:orders]:
                    block = doubles[ki, kj, ka].transpose(2, 3, 1, 0)
                    T2[ka, kj] -= block[:, orb - nocc]

    if adc.method == 'adc(3)':
        _add_third_order_transition(adc, T1, orb, kshift)
    # Include exchange of the two holes in the spin-adapted row.
    row = np.empty(adc.vector_size(), dtype=T2.dtype)
    row[:adc.n_singles] = T1
    output = row[adc.n_singles:].reshape(adc.doubles_shape)
    partners = adc.khelper.kconserv[kshift]
    for ka, ki in np.ndindex(T2.shape[:2]):
        kj = partners[ki, ka]
        output[ka, ki] = (
            2 * T2[ka, ki]
            - T2[ka, kj].swapaxes(1, 2))
    return row


def _add_third_order_transition(adc, T1, orb, kshift):
    """Add third-order singles terms for one transition orbital."""
    nkpts, nocc = adc.nkpts, adc.nocc
    t1_2 = adc.t1[0]
    t2_1, t2_2 = adc.t2[:2]
    if orb < nocc:
        for kk in range(nkpts):
            for kc in range(nkpts):
                kd = adc.khelper.kconserv[kk, kc, kshift]
                ki = adc.khelper.kconserv[kd, kk, kc]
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


class KRADCIP(kadc_rhf.KRADCBase):
    r"""Solve IP-ADC in the 1h and 2h1p basis for a KRHF reference.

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
        get_trans_moments_orbital: Build the effective ionization transition
            vector for one MO.
        make_rdm1_eigenvectors: Contract left/right charged vectors into an
            active MO density.

    Examples:
        Create the two-k-point helium reference below; lattice vectors
        are in Angstrom and energies are in Hartree:

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCIP
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcip = KRADCIP(kmf).run(0)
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

    _stream = kadc_rhf_ip_stream
    _strength_label = 'Spec factor'

    make_rdm1_eigenvectors = kadc_rdm.make_rdm1_eigenvectors
    _add_state_density = kadc_rdm.add_ip_density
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

    def _worker_blocks(self):
        """Keep the hole ladder and higher-order IP coupling blocks."""
        blocks = {'ovoo'}
        if self.method != 'adc(2)':
            blocks.update(('oooo', 'oovv', 'ovvo'))
        if self.method == 'adc(3)':
            blocks.update(('ovvv', 'Lov', 'Lvv'))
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
