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

r"""Restricted ADC reference, amplitude and shared excitation-driver routines.

KRADCBase supplies reference data; KRADCIP, KRADCEA and KRADCEE solve
their respective excitation sectors. Ground-state correlation energies are in
Hartree per primitive cell; excitation roots are in Hartree and ordered
by the selected kptlist. Active coefficients and amplitudes use KMP2
padding to accommodate unequal orbital counts across the k mesh.

Each numerical example includes imports and builds its own two-k-point
helium reference ``kmf``. Ground amplitudes are
stored on the driver rather than returned by ground_state_energy().
"""
from types import SimpleNamespace
import copy
import tempfile
import time

import h5py
import numpy as np

from pyscf import __config__, lib
from pyscf.data.nist import HARTREE2EV
from pyscf.lib import logger
from pyscf.lib.parameters import LOOSE_ZERO_TOL
from pyscf.pbc import df, gto, scf
from pyscf.pbc.adc import kadc_ao2mo, kadc_solver
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.lib import (
    check_implemented, einsum, log_table, validate,
)
from pyscf.pbc.cc.kccsd_rhf import _get_epq
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import (
    _add_padding,
    get_frozen_mask,
    get_nmo,
    get_nocc,
    padded_mo_coeff,
    padding_k_idx,
)
from pyscf.pbc.scf.hf import INVALID_ORBITAL_ENERGY


# Note : All integrals are in Chemist's notation except for vvvv
#        Eg.of momentum conservation :
#        Chemist's  oovv(ijab) : ki - kj + ka - kb
#        Amplitudes t2(ijab)  : ki + kj - ka - kba

def make_ref_rdm1(adc, with_frozen=True, ao_repr=False):
    r"""Build the spin-summed reference one-particle density matrix.

    The MO density :math:`D_{pq}(k) = \sum_\sigma
    \langle a^\dagger_{qk\sigma} a_{pk\sigma}\rangle` includes corrections
    through second order for ADC(2)/ADC(2)-x and third order for ADC(3).
    Occupied-virtual terms follow approx_trans_moments. The average trace
    over the k mesh gives the active electron count before frozen occupied
    orbitals are restored. In the AO basis, :math:`D^{AO}=C D^{MO} C^\dagger`.

    Args:
        adc (KRADCBase): Reference with previously computed t1 and t2.
        with_frozen (bool): Restore frozen occupied/virtual orbitals to the
            MO density. Frozen occupied diagonal entries are two.
        ao_repr (bool): Transform to the AO basis; otherwise return the MO
            density, including active-space padding when with_frozen=False.

    Returns:
        ndarray: Complex Hermitian density with shape (nkpts, norb, norb).
        norb is nao in the AO basis, the full MO count when frozen orbitals
        are restored, or the padded active MO count otherwise.

    Examples:
        Create the two-k-point helium reference below; lattice vectors
        are in Angstrom and energies are in Hartree:

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcbase = KRADCBase(kmf).run(0)
        >>> density = mykradcbase.make_ref_rdm1()
        >>> density.shape
        (2, 2, 2)
        >>> round(float(np.trace(density, axis1=1, axis2=2).real.mean()), 6)
        2.0
        >>> mykradcbase.make_ref_rdm1(ao_repr=True).shape
        (2, 2, 2)
    """

    adc.method = check_implemented(adc.method)

    t1 = adc.t1
    t2 = adc.t2
    t2_ov = t1[0]
    t1_oovv = t2[0]

    nocc = adc.nocc
    nmo = adc.nmo
    nvir = nmo - nocc
    nkpts = adc.nkpts

    # Start from the closed-shell reference occupation.
    OPDM = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
    OPDM[:, :nocc, :nocc] += np.identity(nocc)

    # Contract first-order doubles into the ADC(2) reference density.
    kj, ka = np.indices((nkpts, nkpts))
    idx0 = np.arange(nkpts)[:, None]
    oo = np.zeros((nkpts, nocc, nocc), dtype=np.complex128)
    vv = np.zeros((nkpts, nvir, nvir), dtype=np.complex128)
    for ki in range(nkpts):
        kb = adc.khelper.kconserv[ki, ka, kj]
        t1_oovv_np = np.array(t1_oovv[ki])
        t1_oovv_ijb = t1_oovv_np[idx0, kb]

        oo[ki] -= 2 * einsum(
            'KkIiab,KkJiab->IJ',
            t1_oovv_np, t1_oovv_np.conj())
        oo[ki] += einsum('KkIiab,KkJiba->IJ', t1_oovv_np, t1_oovv_ijb.conj())
        vv += 2 * einsum('kKijBa,kKijAa->KAB', t1_oovv_np, t1_oovv_np.conj())
        vv -= einsum('kKijBa,kKijaA->KAB', t1_oovv_np, t1_oovv_ijb.conj())
        del (t1_oovv_np)
        del (t1_oovv_ijb)

    OPDM[:, :nocc, :nocc] += oo
    OPDM[:, nocc:, nocc:] += vv
    del (oo)
    del (vv)

    if adc.approx_trans_moments is False or adc.method == "adc(3)":
        # Add the singles contribution to the occupied-virtual block.
        OPDM[:, :nocc, nocc:] += t2_ov
        # Recover the virtual-occupied block by Hermitian symmetry.
        OPDM[:, nocc:, :nocc] = OPDM[:, :nocc, nocc:].conj().transpose(0, 2, 1)

    # Include third-order corrections to the reference density.
    if adc.method == "adc(3)":
        t2_oovv = t2[1]

        for ki in range(nkpts):
            for kj in range(nkpts):
                for ka in range(nkpts):
                    kb = adc.khelper.kconserv[ki, ka, kj]
                    # Contract first- and second-order doubles over virtual
                    # pairs.
                    OPDM[ki][:nocc, :nocc] -= 2 * einsum(
                        'Iiab,Jiab->IJ',
                        t1_oovv[ki][kj][ka], t2_oovv[ki][kj][ka].conj())
                    OPDM[ki][:nocc, :nocc] += einsum(
                        'Iiab,Jiba->IJ',
                        t1_oovv[ki][kj][ka], t2_oovv[ki][kj][kb].conj())
                    OPDM[ki][:nocc, :nocc] -= 2 * einsum(
                        'Jiab,Iiab->IJ',
                        t1_oovv[ki][kj][ka].conj(), t2_oovv[ki][kj][ka])
                    OPDM[ki][:nocc, :nocc] += einsum(
                        'Jiab,Iiba->IJ',
                        t1_oovv[ki][kj][ka].conj(), t2_oovv[ki][kj][kb])
                    # Trace the same amplitude products over occupied pairs.
                    OPDM[ka][nocc:, nocc:] += 2 * einsum(
                        'ijBa,ijAa->AB',
                        t1_oovv[ki][kj][ka], t2_oovv[ki][kj][ka].conj())
                    OPDM[ka][nocc:, nocc:] -= einsum(
                        'ijBa,ijaA->AB',
                        t1_oovv[ki][kj][ka], t2_oovv[ki][kj][kb].conj())
                    OPDM[ka][nocc:, nocc:] += 2 * einsum(
                        'ijAa,ijBa->AB',
                        t1_oovv[ki][kj][ka].conj(), t2_oovv[ki][kj][ka])
                    OPDM[ka][nocc:, nocc:] -= einsum(
                        'ijAa,ijaB->AB',
                        t1_oovv[ki][kj][ka].conj(), t2_oovv[ki][kj][kb])

                ka = ki
                kb = kj
                # Mix doubles and singles in the occupied-virtual block.
                OPDM[ki][:nocc, nocc:] += einsum(
                    'IiAa,ia->IA',
                    t1_oovv[ki][kj][ka], t2_ov[kj].conj())
                OPDM[ki][:nocc, nocc:] -= 1 / 2 * einsum(
                    'IiaA,ia->IA',
                    t1_oovv[ki][kj][kb], t2_ov[kj].conj())
            # Complete the Hermitian pair of off-diagonal blocks.
            OPDM[ki][nocc:, :nocc] = OPDM[ki][:nocc, nocc:].conj().T

    # Combine each half-density with its adjoint for the spin sum.
    for ki in range(nkpts):
        OPDM[ki] += OPDM[ki].conj().T

    # Embed the active density in the original MO space at each k point.
    if with_frozen and adc.frozen is not None:
        nmo = max(mo_occ_k.size for mo_occ_k in adc.mo_occ)
        nocc = np.count_nonzero(adc.mo_occ[0] > 0)
        mask = get_frozen_mask(adc)
        dm = np.zeros((nkpts, nmo, nmo), dtype=np.complex128)
        occ_idx = np.arange(nocc)
        k_idx = np.arange(nkpts)
        p_k_idx = padding_k_idx(adc, kind='joint')
        dm[k_idx[:, None], occ_idx, occ_idx] = 2
        for k in k_idx:
            moidx = np.where(mask[k])[0]
            dm[k][moidx[:, None], moidx] = OPDM[k][p_k_idx[k][:, None],
                p_k_idx[k]]
        OPDM = dm

    if ao_repr:
        if with_frozen and adc.frozen is not None:
            mo = [np.pad(c, ((0, 0), (0, nmo - c.shape[1])))
                  for c in map(np.asarray, adc.mo_coeff)]
        else:
            mo = padded_mo_coeff(adc, adc.mo_coeff)
        # AO and active MO dimensions may differ after freezing or FNO.
        OPDM = np.asarray([
            einsum('pI,IJ,qJ->pq', c, OPDM[k], c.conj())
            for k, c in enumerate(mo)])

    return OPDM


def mo_splitter(myadc, kpt=0):
    r"""Partition one k point's MOs into frozen/active occupied/virtual sets.

    Args:
        myadc (KRADCBase): Object supplying nkpts, mo_occ and frozen. Frozen
            orbitals use the KMP2 convention: a count, a shared list of MO
            indices, or one index list per k point. Occupations > 1e-6
            identify occupied MOs; these masks use the original MO ordering.
        kpt (int): K-point index in [0, nkpts), default zero. Selecting one
            k point at a time also supports unequal MO counts across the mesh.

    Returns:
        list[ndarray]: Four one-dimensional boolean masks, in the order
        frozen occupied, active occupied, active virtual, frozen virtual.
        Removed FNO orbitals are classified by get_frozen_mask as frozen;
        orbital_number_lists reports their count separately.

    Raises:
        TypeError: kpt is not an integer.
        IndexError: kpt is outside the sampled mesh.

    Examples:
        Freeze the first two occupied MOs and the last virtual MO of a
        six-orbital model, and display the four masks:

        >>> import numpy as np
        >>> from pyscf.pbc.adc.kadc_rhf import mo_splitter
        >>> from types import SimpleNamespace
        >>> model = SimpleNamespace(
        ...     nkpts=1,
        ...     frozen=[0, 1, 5],
        ...     mo_occ=[np.array([2.0, 2.0, 2.0, 0.0, 0.0, 0.0])])
        >>> masks = mo_splitter(model)
        >>> print('Is Frozen Occupied?', masks[0])
        Is Frozen Occupied? [ True  True False False False False]
        >>> print('Is Active Occupied?', masks[1])
        Is Active Occupied? [False False  True False False False]
        >>> print('Is Active Virtual?', masks[2])
        Is Active Virtual? [False False False  True  True False]
        >>> print('Is Frozen Virtual?', masks[3])
        Is Frozen Virtual? [False False False False False  True]
    """
    if not isinstance(kpt, (int, np.integer)):
        raise TypeError('kpt must be an integer.')
    if not 0 <= kpt < myadc.nkpts:
        raise IndexError('kpt must be between zero and nkpts - 1.')
    active = get_frozen_mask(myadc)[kpt]
    occupied = np.asarray(myadc.mo_occ[kpt]) > 1e-6
    return [occupied & ~active, occupied & active,
            ~occupied & active, ~occupied & ~active]


def orbital_number_lists(myadc):
    r"""Count frozen, active and removed orbitals at every k point.

    Args:
        myadc (KRADCBase): Object supplying the attributes used by mo_splitter
            and, optionally, mo_energy. An energy equal to PySCF's
            INVALID_ORBITAL_ENERGY marks an orbital removed by FNO.

    Returns:
        tuple[ndarray]: Integer arrays of shape (nkpts,) in the order
        frozen occupied, active occupied, active virtual, frozen virtual,
        removed orbitals. Removed orbitals are excluded from frozen virtual
        counts. Without mo_energy, there are no removed orbitals.

    Examples:
        One occupied MO, one active virtual MO and one removed virtual MO:

        >>> import numpy as np
        >>> from pyscf.pbc.adc.kadc_rhf import orbital_number_lists
        >>> from pyscf.pbc.scf.hf import INVALID_ORBITAL_ENERGY
        >>> from types import SimpleNamespace
        >>> model = SimpleNamespace(
        ...     nkpts=1,
        ...     frozen=None,
        ...     mo_occ=[np.array([2.0, 0.0, 0.0])],
        ...     mo_energy=[np.array([-0.5, 0.2, INVALID_ORBITAL_ENERGY])])
        >>> [counts.tolist() for counts in orbital_number_lists(model)]
        [[0], [1], [1], [0], [1]]
    """
    nocc_fr, nocc_ar, nvir_ar, nvir_fr, nremoved = [], [], [], [], []
    for kpt in range(myadc.nkpts):
        frz_occ, act_occ, act_vir, frz_vir = mo_splitter(myadc, kpt)
        # Count removed FNO columns separately from frozen virtual orbitals.
        if getattr(myadc, 'mo_energy', None) is not None:
            valid_k = (np.asarray(
                myadc.mo_energy[kpt]) != INVALID_ORBITAL_ENERGY)
        else:
            valid_k = np.ones(frz_vir.size, dtype=bool)
        nocc_fr.append(np.count_nonzero(frz_occ))
        nocc_ar.append(np.count_nonzero(act_occ))
        nvir_ar.append(np.count_nonzero(act_vir))
        nvir_fr.append(np.count_nonzero(frz_vir & valid_k))
        nremoved.append(np.count_nonzero(~valid_k))
    return (np.array(nocc_fr), np.array(nocc_ar),
            np.array(nvir_ar), np.array(nvir_fr), np.array(nremoved))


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


class KRADCBase(lib.StreamObject):
    r"""Common reference, amplitudes and solver settings for periodic
    restricted ADC.

    As in molecular RADC, ``_scf`` holds the mean-field reference. By default
    the ADC orbital attributes refer to the same arrays as the reference.
    Orbital overrides and frozen natural orbital calculations can replace
    those attributes on the ADC solver. Use KRADCIP, KRADCEA or KRADCEE for
    excitation roots and KRADCBase for reference-only work.

    Args:
        mf (KRHF, Cell or KRADCBase): Periodic reference. A Cell creates a
            density-fitted KRHF at Gamma, with SCF deferred until needed.
            Converting an ADC shares common reference data and amplitudes while
            clearing sector results and caches. Shared scratch arrays remain
            readable if either object recomputes its reference.
        frozen (int or sequence, optional): KMP2 frozen-space specification;
            None inherits the source setting when converting an ADC.
        mo_coeff, mo_occ, mo_energy (sequence[ndarray], optional): Per-k
            orbital overrides. Energies are in Hartree; overrides clear copied
            amplitudes.
        kpts (array_like, optional): Cartesian inverse-Bohr momenta, shape
            (nkpts, 3), for Cell inputs only. None selects one Gamma point.

    Attributes:
        method (str): ``adc(2)``, ``adc(2)-x`` or ``adc(3)``.
        t1, t2: Singles and doubles amplitude tuples, ordered by perturbative
            order. Large doubles tensors remain backed by scratch storage.
        scf_energy (float): Total energy from the SCF reference, in Hartree.
        e_corr (float): Reference correlation energy per primitive cell.
        E, U, P, X: Excitation energies, eigenvectors, strengths and
            spectroscopic amplitudes/transition densities; see kernel().
        T: Flattened EE transition densities, or None without EE properties.
        converged: Boolean array matching E, one flag per root and sector.
        nworkers (int or None): Upper bound on EE-ADC(2) sector processes.
            None uses the current PySCF thread budget, subject to memory
            and scratch availability. Other methods solve sectors serially.
        compute_properties (bool): Compute P and X after diagonalization.
        approx_trans_moments (bool): Omit selected higher-order transition
            amplitudes (default True). Set False for a comparison with the
            default full transition moments of molecular RADC-EE.
        density_gv (ndarray): Reciprocal vector G in inverse Bohr for EE
            density response in periodic mode at physical momentum q + G.
        integral_backend (str): ``auto``, ``incore``, ``outcore`` or
            ``density_fit``; ``df`` is accepted for compatibility.
        chunk_size (int): Cached orbital chunk size; assigning None restores
            automatic selection, and a positive integer fixes it explicitly.

    The inherited run() method returns this object for chaining. Use
    run(0) to prepare only the reference, or run(nroots) for all sectors.
    Use kernel(..., kptlist=...) when selecting individual momentum sectors.

    Methods:
        kernel: Compute the reference and solve :math:`M(k) U_n=E_n U_n`.
        dump_flags: Log the concrete solver class, ADC order and Davidson
            settings.
        ao2mo: Return active-space MO integrals using
            :class:`kadc_ao2mo.AO2MO`.
        vector_size: Return the flattened singles-plus-doubles excitation
            dimension.
        get_imds: Build the charged-sector singles effective-Hamiltonian
            intermediate.
        gen_matvec: Prepare a sector action and Davidson diagonal from shared
            integrals.
        get_properties: Compute strengths and transition amplitudes for one
            sector.
        dump_flags_gs: Log reference settings using the common periodic ADC
            flag printer.
        amplitudes: Populate self.t1, self.t2 and the ladder intermediate.
        correlation_energy: Contract doubles with integrals and store the
            correlation energy.
        get_trans_moments: Assemble the charged transition matrix for every
            active MO.
        ground_state_energy: Compute and store reference amplitudes and
            correlation energy.
        ip_adc: Solve IP-ADC using previously computed reference amplitudes.
        ea_adc: Solve EA-ADC using previously computed reference amplitudes.
        ee_adc: Solve EE-ADC using previously computed reference amplitudes.
        density_fit: Attach a density-fitting object for subsequent
            transformations.
        make_rdm1: Build charged-state one-particle densities after an IP/EA
            run.
        make_ref_rdm1: Build the reference one-particle density matrix.
        get_nocc, get_nmo: Count active occupied and total orbitals.

    Examples:
        Two k points for a helium crystal with two s basis functions per
        atom. The lattice length is in Angstrom (PySCF's default unit):

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase, KRADCEE, KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcbase = KRADCBase(kmf)
        >>> ground_state_energy = mykradcbase.ground_state_energy()
        >>> round(ground_state_energy, 8)
        -0.00416766
        >>> amp_singles, amp_doubles = mykradcbase.t1, mykradcbase.t2
        >>> amp_doubles[0].shape
        (2, 2, 2, 1, 1, 1, 1)
        >>> mykradcee = KRADCEE(mykradcbase)
        >>> excitation_results = mykradcee.kernel(nroots=2, kptlist=[0])
        >>> excited_energies = mykradcee.E
        >>> excited_energies.round(6).tolist()
        [[1.756312, 2.102047]]
        >>> mykradcee.U.shape, mykradcee.P.shape, mykradcee.X.shape
        ((1, 2, 10), (1, 2), (1, 2, 2, 2, 2))
        >>> mykradcea = KRADCEA(mykradcee)
        >>> type(mykradcea) is KRADCEA
        True
        >>> mykradcea.e_corr == mykradcee.e_corr, mykradcea.E is None
        (True, True)
    """

    _keys = {
        'cell', 'kpts', 'khelper', 'exxdiv', 'method', 'frozen',
        'mo_coeff', 'mo_occ', 'mo_energy', 'scf_energy', 'e_corr', 't1', 't2',
        'nroots', 'nworkers', 'max_space', 'max_cycle', 'conv_tol', 'tol_residual',
        'incore_complete', 'compute_properties', 'approx_trans_moments',
        'integral_backend', 'chunk_size', 'keep_exxdiv', 'with_df', 'naux',
        'if_heri_eris', 'eris', 'if_naf', 'thresh_naf', 'if_corr',
        'oscillator_strength_mode', 'density_gv', 'imds',
        'E', 'T', 'U', 'X', 'P', 'converged',
    }

    # Sector controls for calls that use the driver defaults.
    nroots = 1
    nworkers = None
    incore_complete = False
    compute_properties = True
    approx_trans_moments = True
    keep_exxdiv = False
    if_heri_eris = False
    if_naf = False
    if_corr = True
    _strength_label = None
    _neutral = False

    # Only common reference data survive a sector conversion.
    _reference_keys = _keys - {'E', 'T', 'U', 'X', 'P', 'converged',
                               'chunk_size'}

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None,
                 mo_energy=None, kpts=None):
        r"""Initialize reference data without computing amplitudes or roots.

        Args:
            mf (KRHF, Cell or KRADCBase): Restricted periodic reference. A Cell
                creates a density-fitted KRHF with exxdiv=None; SCF runs lazily
                when orbital data are needed. An ADC instance shares reference
                orbitals, amplitudes and common settings with the new object.
            frozen (int or sequence, optional): KMP2 frozen-space
                specification. None inherits the source setting for ADC-to-ADC
                conversion.
            mo_coeff, mo_occ, mo_energy (sequence[ndarray], optional): Per-k
                orbital overrides, with energies in Hartree. Changing reference
                data discards copied amplitudes and correlation energy.
            kpts (array_like, optional): Shape (nkpts, 3), Cartesian inverse
                Bohr. Used only for Cell inputs; None selects Gamma.

        Returns:
            None: Set ADC(2) defaults for a new SCF/Cell reference. ADC
            conversion preserves common settings and reference data, clears
            sector results and caches, and shares the amplitude-storage owner
            to keep scratch arrays alive without retaining the source solver.
            Mutable bookkeeping and density_gv are copied independently.

        Examples:
            Construct from a Cell and convert sectors without running SCF.
            The lattice length below is in Angstrom:

            >>> import numpy as np
            >>> from pyscf.pbc import gto
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEE, KRADCEA
            >>> cell = gto.M(atom='He 0 0 0', a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]], verbose=0)
            >>> mykradcee = KRADCEE(cell)
            >>> mykradcea = KRADCEA(mykradcee)
            >>> mykradcea.mo_coeff is None, mykradcea.nkpts
            (True, 1)
            >>> type(mykradcea) is KRADCEA
            True
        """
        if isinstance(mf, KRADCBase):
            self._init_from_adc(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
        else:
            self._init_from_scf(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
            self._init_defaults()
        # Both construction paths start with empty orbital/sector caches.
        self._padded_orbitals = None
        self._ee_momentum = {}
        self._transition_cache = {}
        self._clear_excitations()

    def _init_from_adc(self, mf, frozen, mo_coeff, mo_occ, mo_energy, kpts):
        """Share a reference unless the new driver overrides its orbitals."""
        if kpts is not None:
            raise ValueError(
                'Supply kpts only with a Cell; an ADC object inherits '
                'the k-point mesh of its reference.')
        self._init_from_ground_state(mf)
        overrides = {'frozen': frozen, 'mo_coeff': mo_coeff,
                     'mo_occ': mo_occ, 'mo_energy': mo_energy}
        if any(value is not None for value in overrides.values()):
            for key, value in overrides.items():
                if value is not None:
                    setattr(self, key, value)
            self.t1 = self.t2 = self.e_corr = None
            self.imds = SimpleNamespace()
            self._nocc = self._nmo = self._nvir = None

    def _init_from_scf(self, mf, frozen, mo_coeff, mo_occ, mo_energy, kpts):
        """Bind a cell or KRHF reference without starting an SCF calculation."""
        # Cell inputs create a KRHF reference; SCF remains deferred.
        if isinstance(mf, gto.Cell):
            mesh = np.zeros((1, 3)) if kpts is None else np.asarray(kpts)
            mf = scf.KRHF(mf, mesh, exxdiv=None).density_fit()
        elif kpts is not None:
            raise ValueError(
                'Supply kpts only with a Cell; an SCF reference already '
                'defines its k-point mesh.')
        if not isinstance(mf, scf.khf.KSCF):
            raise TypeError('Expected a periodic Cell, KRHF or KRADCBase.')
        if not isinstance(mf, scf.khf.KRHF):
            mf = mf.to_rhf()
        self.frozen = frozen
        # Reuse reference orbitals, excluding invalid-energy FNO columns.
        self._scf = mf
        self.cell, self.kpts = mf.cell, mf.kpts
        self.exxdiv = mf.exxdiv
        self.stdout, self.verbose = mf.stdout, mf.verbose
        self.max_memory = mf.max_memory
        self.scf_energy = mf.e_tot
        self.khelper = kpts_helper.KptsHelper(mf.cell, mf.kpts)
        self.mo_coeff = mf.mo_coeff if mo_coeff is None else mo_coeff
        self.mo_occ = mf.mo_occ if mo_occ is None else mo_occ
        self.mo_energy = mf.mo_energy if mo_energy is None else mo_energy
        if (self.mo_coeff is mf.mo_coeff and self.mo_energy is not None
                and any(np.any(np.asarray(e) == INVALID_ORBITAL_ENERGY)
                        for e in self.mo_energy)):
            valid = [np.asarray(e) != INVALID_ORBITAL_ENERGY
                     for e in self.mo_energy]
            self.mo_coeff = [np.asarray(c)[:, v]
                             for c, v in zip(self.mo_coeff, valid)]
            self.mo_occ = [np.asarray(o)[v]
                           for o, v in zip(self.mo_occ, valid)]
            self.mo_energy = [np.asarray(e)[v]
                              for e, v in zip(self.mo_energy, valid)]

    def _init_defaults(self):
        """Initialize solver controls and empty reference buffers."""
        # Set the ADC approximation, Davidson controls and property flags.
        self.method = 'adc(2)'
        self.max_space = getattr(__config__, 'adc_kadc_RADC_max_space', 12)
        self.max_cycle = getattr(__config__, 'adc_kadc_RADC_max_cycle', 50)
        self.conv_tol = getattr(__config__, 'adc_kadc_RADC_conv_tol', 1e-7)
        self.tol_residual = getattr(
            __config__, 'adc_kadc_RADC_tol_res', 1e-4)
        self._nocc = self._nmo = self._nvir = None
        self.t1 = self.t2 = self.e_corr = None
        self._chunk_size = None
        self._chunk_size_manual = False
        self.imds = SimpleNamespace()
        self.naux = None
        self.thresh_naf = 1e-2
        self.eris = None
        # Backends: auto, incore, outcore, density_fit (also spelled df).
        self.integral_backend = 'auto'
        self.density_gv = np.zeros(3)

    def kernel(self, nroots=None, guess=None, eris=None, kptlist=None):
        r"""Compute the reference and solve :math:`M(k) U_n=E_n U_n`.

        Args:
            nroots (int, optional): Roots per selected momentum sector, capped
                at vector_size(). None uses self.nroots. A nonpositive value
                requests only the ground-state calculation.
            guess (array_like, optional): Trial vectors with shape
                (len(kptlist), nroots, vector_size()), in kptlist order.
            eris (_ChemistsERIs, optional): Pretransformed integrals.
            kptlist: Momentum-sector indices, defaulting to every k point.

        Returns:
            tuple: E, U, P, X for an excited-state run; these are also stored
                on the driver. E/P have shape (nsectors, nroots), and U has
                shape (nsectors, nroots, vector_size()). X has shape
                (nsectors, nmo, nroots) for IP/EA, or
                (nsectors, nroots, nkpts, nmo, nmo) for EE. E is in Hartree.
                P contains spectral factors (IP/EA) or oscillator strengths
                (EE). With properties disabled, P and X are zero arrays.
                A reference-only run returns scalar e_corr in Hartree and
                clears all excitation results.

        Raises:
            TypeError: nroots is not an integer.
            ValueError: A momentum index or trial vector is invalid.
            NotImplementedError: Positive roots require an excitation solver
                and array-like trial vectors.

        Notes:
            Charged sectors share a singles intermediate across all k points.
            EE builds one per momentum transfer and stores metric-normalized
            eigenvectors. Read E, U, P and X from the solver after kernel().

        Examples:
            Create the two-k-point helium reference below; lattice vectors
            are in Angstrom and energies are in Hartree:

            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEE
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcee = KRADCEE(kmf)
            >>> round(mykradcee.kernel(nroots=0), 8)
            -0.00416766
            >>> excitation_results = mykradcee.kernel(nroots=2, kptlist=[0])
            >>> mykradcee.E.round(6).tolist()
            [[1.756312, 2.102047]]
        """
        if nroots is None:
            nroots = self.nroots
        if not isinstance(nroots, (int, np.integer)):
            raise TypeError('nroots must be an integer.')
        if nroots > 0 and self._strength_label is None:
            raise NotImplementedError('Choose KRADCIP, KRADCEA or KRADCEE for '
                                      'excitation calculations.')
        # Rebuild reference data shared by all requested momentum sectors.
        self._ee_momentum.clear()
        self._transition_cache.clear()
        start = logger.process_clock(), logger.perf_counter()
        eris = self._compute_reference(eris)
        logger.timer_debug1(self, 'ADC reference', *start)
        if nroots < 1:
            self._clear_excitations()
            return self.e_corr

        started = logger.process_clock(), logger.perf_counter()
        log = logger.Logger(self.stdout, self.verbose)
        self.dump_flags()
        nroots = min(nroots, self.vector_size())
        kptlist, guess = kadc_solver.validate_sectors(
                self.nkpts, kptlist, guess)
        evals, evecs, P, X, conv = self._solve_sectors(
            eris, kptlist, nroots, guess)

        # Publish results only after all selected sectors have been solved.
        self._kptlist = kptlist
        self.E, self.U, self.P, self.converged = evals, evecs, P, conv
        self._save_transitions(X)
        nfalse = conv.size - np.count_nonzero(conv)
        if nfalse:
            log.warn('Davidson iterations for %d root(s) did not converge.',
                     nfalse)
        if self.verbose >= logger.INFO:
            self._log_roots()
        log.timer('ADC', *started)
        return evals, evecs, P, X

    def _solve_sectors(self, eris, kptlist, nroots, guess):
        """Solve the requested sectors in order, sharing any charged IMDS."""
        return kadc_solver.solve_sectors(self, eris, kptlist, nroots, guess)

    def _save_transitions(self, X):
        """Keep the complete set of transition arrays in kptlist order."""
        self.X = X

    def _log_roots(self):
        """Report the energies and optional strengths in requested order."""
        data = {'Method': [], 'k': [], 'Root': [], 'Energy (Eh)': [],
                'Energy (eV)': []}
        if self.compute_properties:
            data[self._strength_label] = []
        data['Converged'] = []
        for k, kshift in enumerate(self._kptlist):
            for root in range(self.E.shape[1]):
                data['Method'].append(self.method)
                data['k'].append(kshift)
                data['Root'].append(root)
                data['Energy (Eh)'].append(f'{self.E[k, root]:.10f}')
                data['Energy (eV)'].append(
                    f'{self.E[k, root] * HARTREE2EV:.8f}')
                if self.compute_properties:
                    data[self._strength_label].append(f'{self.P[k, root]:.8f}')
                data['Converged'].append(self.converged[k, root])
        log_table(self, data, 'ADC calculation summary')

    def _compute_reference(self, eris=None):
        r"""Validate settings, transform integrals, and populate reference
        results.

        Args:
            eris (_ChemistsERIs, optional): Existing active-space integrals.
                With
                None, transform using ao2mo() after invalidating cached
                padding.

        Returns:
            _ChemistsERIs: Integral container used for the amplitude and energy
            calculation. Store amplitudes in t1/t2 and the per-cell Hartree
            energy
            in e_corr. If if_heri_eris is True, also retain the container as
            eris.
            This helper logs settings and orbital information and finalizes the
            run.
        """
        self._ensure_reference()
        self._invalidate_orbitals()
        if self.mo_coeff is None or self.mo_occ is None:
            raise ValueError('MO coefficients and occupations are required.')
        validate(self)
        self.dump_flags_gs()
        self._dump_orbital_info()
        # Use the same MO integrals for amplitudes and correlation energy.
        if eris is None:
            eris = self.ao2mo()
        self.amplitudes(eris)
        self.correlation_energy(eris)
        self._finalize()
        if self.if_heri_eris:
            self.eris = eris
        return eris

    def _clear_excitations(self):
        r"""Clear saved excited-state data after a reference-only calculation.

        Returns:
            None: Set E, U, P, X, T, converged and _adc_es to None.
            Ground-state
            amplitudes, correlation energy and reference orbitals remain
            available.
            This avoids exposing roots from an earlier run after
            kernel(nroots=0).
        """
        self.E = self.U = self.P = self.X = self.T = None
        self.converged = None
        self._adc_es = None
        self._kptlist = None

    def _invalidate_orbitals(self):
        r"""Discard cached padding and any automatically estimated chunk size.

        Returns:
            None: The next orbital-property access rebuilds active padding, and
            the next automatic chunk_size access estimates memory again. A
            manual
            chunk choice is retained. This helper does not recompute
            amplitudes,
            invalidate an external integral container, or clear solver momentum
            maps.
        """
        self._padded_orbitals = None
        if not self._chunk_size_manual:
            self._chunk_size = None

    def dump_flags(self, verbose=None):
        r"""Log the concrete solver class, ADC order and Davidson settings.

        Args:
            verbose (int, optional): Logging level; None uses self.verbose.

        Returns:
            KRADCBase: This object, for PySCF method chaining.

        Examples:
            For an initialized sector solver, call ``solver.dump_flags()``.
        """
        log = logger.new_logger(self, verbose)
        log.info('******** %s / %s ********', type(self).__name__, self.method)
        log.info('max_space = %d; max_cycle = %d',
                 self.max_space, self.max_cycle)
        log.info('conv_tol = %s; tol_residual = %s',
                 self.conv_tol, self.tol_residual)
        log.info('max_memory %d MB (current use %d MB)',
                 self.max_memory, lib.current_memory()[0])
        return self

    def ao2mo(self, backend=None):
        r"""Return active-space MO integrals using :class:`kadc_ao2mo.AO2MO`.

        Args:
            backend (str, optional): Override integral_backend for this call.

        Returns:
            _ChemistsERIs: The owner of arrays, DF factors and scratch files.

        Raises:
            ValueError: The requested integral backend is unknown.

        Examples:
            Create the two-k-point helium reference below; lattice vectors
            are in Angstrom and energies are in Hartree:

            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> with mykradcbase.ao2mo('density_fit') as eris:
            ...     print(eris.ovov.shape)
            (2, 2, 2, 1, 1, 1, 1)
        """
        return kadc_ao2mo.ao2mo(self, backend)

    def vector_size(self):
        r"""Return the flattened singles-plus-doubles excitation dimension.

        Returns:
            int: n_singles + n_doubles, in the concrete sector's C-order
            layout.

        Examples:
            Use ``np.zeros(solver.vector_size())`` for one trial vector.
        """
        return self.n_singles + self.n_doubles

    def get_imds(self, eris=None, kshift=0):
        r"""Build the charged-sector singles effective-Hamiltonian
        intermediate.

        The zeroth-order matrix is diagonal in the canonical orbital energies.
        Ground-state doubles and integral contractions add second-order terms,
        plus third-order terms for ADC(3). ADC(2)-x retains ADC(2)'s singles
        intermediate. In the physical ionization matrix, the singles block is
        -M_ij[kshift] for IP and M_ab[kshift] for EA; orbital-energy signs are
        retained in this intermediate.

        Args:
            eris (_ChemistsERIs, optional): Active MO integral container. With
                None, call ao2mo(). Reference t1/t2 must already be available.

            kshift (int): Accepted for the common solver interface. Charged
                intermediates contain all momenta, independent of this value.

        Returns:
            ndarray: Shape (nkpts, nocc, nocc) for IP or (nkpts, nvir, nvir)
            for EA, including the requested perturbative corrections. This is
            the singles intermediate, rather than the complete
            singles-plus-doubles excitation matrix.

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
            ...     intermediate = mykradcip.get_imds(eris)
            >>> intermediate.shape
            (2, 1, 1)
        """
        self.method = check_implemented(self.method)
        if eris is None:
            eris = self.ao2mo()
        # Accumulate charged singles corrections in the orbital-energy block.
        singles_ham = self._get_adc0_ham()
        self._get_adc2_ham(eris, singles_ham)
        if self.method == 'adc(3)':
            self._get_adc3_ham(eris, singles_ham)
        return singles_ham

    def _init_guess(self, nroots=None, diag=None, ascending=True,
                    type_=None, ini=None, kshift=None):
        r"""Build sector unit guesses or validate supplied root vectors.

        Args:
            nroots (int): Number of guesses, from 1 to vector_size().
            diag (ndarray, optional): Preconditioner of length vector_size().
                With None, obtain it from get_diag(kshift).
            ascending (bool): Choose the lowest diagonal entries first;
                False chooses the highest. Ignored for supplied vectors.
            type_ (str, optional): None selects unit guesses; 'read' selects
                ini. Other values are unsupported.
            ini (array_like, optional): Input of shape (nroots, vector_size()).
                A copy is made and frozen/padded components are zeroed.
            kshift (int, optional): Momentum sector, defaulting to zero.

        Returns:
            list[ndarray]: nroots vectors of length vector_size(). Invalid
            input shapes and zero-norm guesses raise ValueError.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = KRADCIP(kmf)
            >>> guesses = mykradcip._init_guess(2, diag=np.arange(5.0))
            >>> [int(np.argmax(vector)) for vector in guesses]
            [0, 1]
        """
        if nroots is None:
            nroots = self.nroots
        if type_ not in (None, 'read'):
            raise NotImplementedError(f'Unknown initial-guess type: {type_!r}')
        dim = self.vector_size()
        if not 1 <= nroots <= dim:
            raise ValueError('nroots must be between 1 and vector_size().')
        # Project supplied trial vectors onto the active orbital space.
        if type_ == 'read':
            g = np.asarray(ini).T.copy()
            if g.shape != (dim, nroots):
                raise ValueError(
                    f'Shape of guess each k point should be ({dim},{nroots})')
            for root in range(nroots):
                singles = g[:self.n_singles, root]
                doubles = g[self.n_singles:, root].reshape(self.doubles_shape)
                singles, doubles = self._mask_frozen(
                    singles, doubles, 0 if kshift is None else kshift,
                    const=0.0)
                g[:, root] = np.hstack((singles, doubles.ravel()))
        else:
            # Seed Davidson with unit vectors at the selected diagonal entries.
            if diag is None:
                diag = self.get_diag(0 if kshift is None else kshift)
            order = np.argsort(diag)
            if not ascending:
                order = order[::-1]
            g = np.zeros((dim, nroots), dtype=diag.dtype)
            g[order[:nroots], np.arange(nroots)] = 1
        for root in range(nroots):
            if np.linalg.norm(g[:, root]) < LOOSE_ZERO_TOL:
                raise ValueError(f'Guess vector {root} has zero norm; '
                                 'check frozen orbitals and the input.')
        return [g[:, root] for root in range(nroots)]

    def gen_matvec(self, kshift, imds=None, eris=None):
        r"""Prepare a sector action and Davidson diagonal from shared
        integrals.

        Args:
            kshift (int): Momentum sector.
            imds (ndarray, optional): Singles intermediate; None builds it for
                kshift. Charged intermediates contain all one-particle momenta.
            eris (_ChemistsERIs, optional): Open active integral owner. None
                transforms once, then reuses it for the action and diagonal.

        Returns:
            tuple[callable, ndarray]: Matrix action sigma(r) and flat diagonal,
            each using the same singles intermediate and active orbital layout.
            Keep any supplied integral owner open while using the action.

        Examples:
            After preparing the ground state, use the same integrals to
            form the action and its diagonal::

                action, diagonal = solver.gen_matvec(0, eris=eris)
                sigma = action(trial_vector)
        """
        if eris is None:
            eris = self.ao2mo()
        if imds is None:
            imds = self.get_imds(eris=eris, kshift=kshift)
        return (self.matvec(kshift, imds, eris),
                self.get_diag(kshift, imds, eris))

    def get_properties(self, kshift, U, nroots=None, *, energies=None):
        r"""Compute strengths and transition amplitudes for one sector.

        Args:
            kshift (int): Momentum sector of the supplied roots.
            U (ndarray): Eigenvector columns of shape (vector_size(), nroots).
                IP and EA normalize these in place. EE uses a normalized copy.
            nroots (int, optional): Number of roots. Defaults to self.nroots.
            energies (array_like, optional): EE excitation energies in Hartree,
                one per column. May be omitted for the first n saved roots in
                their original order. Charged strengths are energy independent.

        Returns:
            tuple: Real strengths P of shape (nroots,) and amplitudes X. For
            IP/EA, X has shape (nmo, nroots) and P contains spin-summed pole
            strengths. For EE, X contains spin-free transition MO densities of
            shape (nroots, nkpts, nmo, nmo). P contains dimensionless
            oscillator strengths for the selected convention.

        Notes:
            The default EE mode, 'supercell', uses the same electronic dipole
            as molecular RADC on the commensurate Gamma supercell. In atomic
            units, :math:`f_n=(4/3) E_n \sum_\alpha
            |\sum_{kpq} d^\alpha_{kpq} X_{nkpq}|^2` for the spin-free singlet
            density and electronic dipole d. This is the total strength for
            that finite supercell and its choice of images.

            Set oscillator_strength_mode='periodic' for per-cell intensities:
            isotropic velocity-gauge strengths at zero transfer and generalized
            oscillator strengths at finite Q = -kpts[kshift] + density_gv.

        Raises:
            ValueError: Root dimensions or energies are invalid, the EE mode
                is unknown, or the mesh cannot form the requested supercell.
            NotImplementedError: In periodic mode the optical velocity
                operator for a non-GTH effective core potential is unavailable.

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
            >>> strengths, amplitudes = mykradcip.get_properties(
            ...     0, mykradcip.U[0].T.copy(), 1)
            >>> strengths.shape, amplitudes.shape
            ((1,), (2, 1))
        """
        if nroots is None:
            nroots = self.nroots
        if U.shape != (self.vector_size(), nroots):
            raise ValueError('U must have shape (vector_size(), nroots).')
        return self._root_properties(kshift, U, nroots, energies)

    def _ensure_reference(self):
        r"""Run the underlying KRHF if necessary and fill missing orbital data.

        Returns:
            None: Populate missing MO arrays and scf_energy from the reference.
            Explicit orbital overrides are retained. Reusing a converged SCF
            reference does not trigger another Hartree-Fock calculation.
        """
        if any(value is None for value in
               (self.mo_coeff, self.mo_occ, self.mo_energy)):
            if any(value is None for value in
                   (self._scf.mo_coeff, self._scf.mo_occ,
                    self._scf.mo_energy)):
                self._scf.kernel()
            for name in ('mo_coeff', 'mo_occ', 'mo_energy'):
                if getattr(self, name) is None:
                    setattr(self, name, getattr(self._scf, name))
            self.scf_energy = self._scf.e_tot

    def dump_flags_gs(self, verbose=None):
        r"""Log reference settings using the common periodic ADC flag printer.

        Args:
            verbose (int, optional): Logging level; None uses self.verbose.

        Returns:
            KRADCBase: This object.

        Examples:
            Use ``solver.dump_flags_gs()`` to log the reference settings.
        """
        return self.dump_flags(verbose)

    def _dump_orbital_info(self):
        r"""Log the active, frozen and removed orbital counts for each k point.

        Returns:
            None: Write a common INFO table using orbital_number_lists() and
            log_table(). Also log explicit per-k frozen-index lists when
            present.
            The table reports removed FNO orbitals separately from frozen
            virtuals
            and follows the driver's stdout/verbosity settings.
        """
        frozen_occ, active_occ, active_vir, frozen_vir, removed = (
            orbital_number_lists(self))
        data = {'k': range(self.nkpts), 'Frozen occ': frozen_occ,
                'Frozen vir': frozen_vir, 'Active occ': active_occ,
                'Active vir': active_vir, 'Removed': removed}
        log_table(self, data, 'ADC orbital information')
        if (isinstance(self.frozen, (list, tuple, np.ndarray))
                and len(self.frozen)
                and isinstance(self.frozen[0], (list, tuple, np.ndarray))):
            logger.info(self, f'Frozen orbital lists: {self.frozen}')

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
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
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

        cput0 = log.timer_debug1(
            'Completed t2_1 amplitude calculation', *cput0)

        t1_2 = None
        if self.approx_trans_moments is False or self.method == "adc(3)":
            # Build second-order singles from the first-order doubles.
            t1_2 = np.zeros((nkpts, nocc, nvir), dtype=t2_1.dtype)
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
                            eris_ovvv = eris.ovvv[:]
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

        if (self.method == 'adc(3)' or
                (not self.approx_trans_moments and
                 (self.method == 'adc(2)-x' or self._neutral))):
            # Build second-order doubles and retain the virtual ladder.
            t2_1_vvvv = f.create_dataset(
                't2_1_vvvv',
                (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir),
                dtype=eris.ovov.dtype)
            t2_2 = f.create_dataset(
                't2_2',
                (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir),
                dtype=eris.ovov.dtype)
            from pyscf.pbc.adc import kadc_amplitudes
            kadc_amplitudes.second_order_doubles(
                self, eris, t2_1, t2_1_vvvv, t2_2,
                nonzero_opadding, nonzero_vpadding)

            cput0 = log.timer_debug1(
                'Completed t2_2 amplitude calculation', *cput0)

            # Exact third-order transition moments also need third-order
            # singles.
            if (self.method == "adc(3)"
                    and self.approx_trans_moments is False):
                from pyscf.pbc.adc.lib import MomentumContractions
                from pyscf.pbc.adc.kadc_ee_terms import SINGLES_AMPLITUDES_3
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
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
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
        for ki, kj, ka in kpts_helper.loop_kkk(self.nkpts):
            amplitude = self.t2[0][ki, kj, ka]
            if self.method == 'adc(3)':
                amplitude = amplitude + self.t2[1][ki, kj, ka]
            energy += 2 * einsum('ijab,iajb', amplitude, eris.ovov[ki, ka, kj])
            energy -= einsum('ijab,jaib', amplitude, eris.ovov[kj, ka, ki])
        self.e_corr = float(energy.real / self.nkpts)
        return self.e_corr

    def _finalize(self):
        r"""Log the computed reference correlation energy per primitive cell.

        Returns:
            KRADCBase: This object with e_corr stored in Hartree per cell.
        """
        logger.note(self, 'MP%s correlation energy per cell (Eh) = %.8f',
                    self.method[4], self.e_corr)
        return self

    def _mask_frozen(self, singles, doubles, kshift, const=0.0):
        r"""Return neutral vector blocks unchanged; charged classes mask
        padding.

        Args:
            singles (ndarray): Flattened singles block.
            doubles (ndarray): Doubles block with shape doubles_shape.
            kshift (int): Momentum sector.
            const (number): Replacement for masked entries in charged sectors.

        Returns:
            tuple[ndarray, ndarray]: Supplied blocks for EE. IP/EA override
            this method to replace inactive entries with const.
        """
        return singles, doubles

    def get_trans_moments(self, kshift):
        r"""Assemble the charged transition matrix for every active MO.

        Each row is the effective creation/annihilation-operator vector for
        one MO at kshift. It maps normalized ADC eigenvectors to spectroscopic
        amplitudes as :math:`X=T U`; this T does not yet contain a root axis.

        Args:
            kshift (int): Charged momentum sector and orbital k point.

        Returns:
            ndarray: Complex matrix of shape (nmo, vector_size()). MO rows use
            padded active occupied-then-virtual ordering. Perturbative terms
            follow method and approx_trans_moments.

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
            >>> mykradcip.get_trans_moments(0).shape
            (2, 5)
        """
        nmo = self.nmo
        T = []
        for orb in range(nmo):
            T_a = self.get_trans_moments_orbital(orb, kshift)
            T.append(T_a)

        T = np.array(T)
        return T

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

    def __setattr__(self, name, value):
        r"""Assign an attribute, rejecting the removed sector-string settings.

        Args:
            name (str): Attribute name.
            value: New value.

        Raises:
            AttributeError: type_ or method_type is supplied. Construct
                KRADCIP, KRADCEA or KRADCEE to select the sector; type(obj)
                identifies it.
        """
        if name in ('type_', 'method_type'):
            raise AttributeError('Select a sector with KRADCIP, KRADCEA or '
                                 'KRADCEE; inspect it with type(obj).')
        super().__setattr__(name, value)

    def _pad_orbitals(self):
        r"""Construct or reuse active-space coefficients and energies with KMP2
        padding.

        Returns:
            tuple[ndarray, ndarray, ndarray]: Cached (coefficients, occupied
            energies, virtual energies), shaped (nkpts, nao, nmo), (nkpts,
            nocc)
            and (nkpts, nvir). Energies are in Hartree. Arrays are shared
            cached
            objects; changing reference orbitals requires
            _invalidate_orbitals()
            before a fresh padding pass.
        """
        self._ensure_reference()
        if self._padded_orbitals is None:
            coeff, energy = _add_padding(self, self.mo_coeff, self.mo_energy)
            energy = np.asarray(energy)
            self._padded_orbitals = (coeff, energy[:, :self.nocc],
                                    energy[:, self.nocc:])
        return self._padded_orbitals

    def _init_from_ground_state(self, adc):
        r"""Copy shared reference data and its amplitude-storage owner.

        Args:
            adc (KRADCBase): Reference or sector solver to convert.

        Returns:
            None: Preserve common reference/settings attributes and dimensional
            overrides. Copy mutable bookkeeping and share the amplitude-storage
            owner without retaining the source solver. Sector results, caches
            and FNO-only settings are excluded from the converted object.
        """
        # Share the reference arrays and copy per-solver bookkeeping below.
        missing = object()
        for key in self._reference_keys:
            value = getattr(adc, key, missing)
            if value is not missing and value is not getattr(
                    type(self), key, missing):
                setattr(self, key, value)
        for key in ('_scf', '_nocc', '_nmo', '_nvir', '_chunk_size',
                    '_chunk_size_manual', 'stdout', 'verbose', 'max_memory'):
            setattr(self, key, getattr(adc, key))
        self.imds = copy.copy(adc.imds)
        self.frozen = copy.deepcopy(adc.frozen)
        self.density_gv = np.asarray(adc.density_gv).copy()
        self._amp_storage = getattr(adc, '_amp_storage', None)

    def ground_state_energy(self, eris=None):
        r"""Compute and store reference amplitudes and correlation energy.

        Args:
            eris (_ChemistsERIs, optional): Pretransformed active integrals.

        Returns:
            float: Correlation energy per primitive cell, in Hartree.
                The amplitudes are available as self.t1 and self.t2.
                This is the correlation contribution, not the SCF total.

        Examples:
            Create the two-k-point helium reference below; lattice vectors
            are in Angstrom and energies are in Hartree:

            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> round(mykradcbase.ground_state_energy(), 8)
            -0.00416766
            >>> mykradcbase.t2[0].shape
            (2, 2, 2, 1, 1, 1, 1)
        """
        started = logger.process_clock(), logger.perf_counter()
        self._compute_reference(eris)
        logger.timer(self, 'ground-state ADC', *started)
        return self.e_corr

    def __del__(self):
        r"""Release owned amplitude scratch files during object finalization.

        Returns:
            None: Delegate to _close_amp_scratch(). Shared scratch arrays
            remain valid while another converted ADC retains their owner.
        """
        self._close_amp_scratch()

    def ip_adc(self, nroots=None, guess=None, eris=None, kptlist=None):
        r"""Solve IP-ADC using previously computed reference amplitudes.

        Args:
            nroots (int): Roots per selected momentum sector, capped at the
                sector vector dimension.
            guess (array_like, optional): Trial vectors with shape
                (len(kptlist), nroots, vector_size()), in requested sector
                order.
            eris (_ChemistsERIs, optional): Pretransformed active MO integrals;
                with None, the sector solver calls ao2mo().
            kptlist (sequence[int], optional): Sector indices, defaulting to
                every k point. Prepare amplitudes with ground_state_energy()
                before invoking this lower-level entry point.

        Returns:
            tuple: E, U, P, X and the sector solver. The first four entries
            follow kernel()'s charged shapes and units.
            Read T/converged and other sector-specific data from the returned
            solver. This helper does not attach it as the driver's _adc_es.

        Prefer kernel() and result attributes in user code; this low-level
        helper retains its return tuple for the common driver dispatch.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = KRADCIP(kmf).run(0)
            >>> excitation_results = mykradcip.kernel(1, kptlist=[0])
            >>> energies = mykradcip.E
            >>> energies.round(6).tolist()
            [[0.371589]]
        """
        from pyscf.pbc.adc.kadc_ip import KRADCIP
        solver = KRADCIP(self)
        return (*solver.kernel(nroots, guess, eris, kptlist), solver)

    def ea_adc(self, nroots=None, guess=None, eris=None, kptlist=None):
        r"""Solve EA-ADC using previously computed reference amplitudes.

        Args:
            nroots (int): Roots per selected momentum sector, capped at the
                sector vector dimension.
            guess (array_like, optional): Trial vectors with shape
                (len(kptlist), nroots, vector_size()), in requested sector
                order.
            eris (_ChemistsERIs, optional): Pretransformed active MO integrals;
                with None, the sector solver calls ao2mo().
            kptlist (sequence[int], optional): Sector indices, defaulting to
                every k point. Prepare amplitudes with ground_state_energy()
                before invoking this lower-level entry point.

        Returns:
            tuple: E, U, P, X and the sector solver. The first four entries
            follow kernel()'s charged shapes and units.
            Read T/converged and other sector-specific data from the returned
            solver. This helper does not attach it as the driver's _adc_es.

        Prefer kernel() and result attributes in user code; this low-level
        helper retains its return tuple for the common driver dispatch.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEA
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcea = KRADCEA(kmf).run(0)
            >>> excitation_results = mykradcea.kernel(1, kptlist=[0])
            >>> energies = mykradcea.E
            >>> energies.round(6).tolist()
            [[1.558245]]
        """
        from pyscf.pbc.adc.kadc_ea import KRADCEA
        solver = KRADCEA(self)
        return (*solver.kernel(nroots, guess, eris, kptlist), solver)

    def ee_adc(self, nroots=None, guess=None, eris=None, kptlist=None):
        r"""Solve EE-ADC using previously computed reference amplitudes.

        Args:
            nroots (int): Roots per selected momentum sector, capped at the
                sector vector dimension.
            guess (array_like, optional): Trial vectors with shape
                (len(kptlist), nroots, vector_size()), in requested sector
                order.
            eris (_ChemistsERIs, optional): Pretransformed active MO integrals;
                with None, the sector solver calls ao2mo().
            kptlist (sequence[int], optional): Sector indices, defaulting to
                every k point. Prepare amplitudes with ground_state_energy()
                before invoking this lower-level entry point.

        Returns:
            tuple: E, U, P, X and the sector solver. The first four entries
            follow kernel()'s neutral shapes and units.
            Read T/converged and other sector-specific data from the returned
            solver. This helper does not attach it as the driver's _adc_es.

        Prefer kernel() and result attributes in user code; this low-level
        helper retains its return tuple for the common driver dispatch.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCEE
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcee = KRADCEE(kmf).run(0)
            >>> excitation_results = mykradcee.kernel(1, kptlist=[0])
            >>> energies = mykradcee.E
            >>> energies.round(6).tolist()
            [[1.756312]]
        """
        from pyscf.pbc.adc.kadc_ee import KRADCEE
        solver = KRADCEE(self)
        return (*solver.kernel(nroots, guess, eris, kptlist), solver)

    def density_fit(self, auxbasis=None, with_df=None):
        r"""Attach a density-fitting object for subsequent transformations.

        Args:
            auxbasis: Auxiliary basis passed to the periodic DF object.
                With None, inherit the SCF object's auxiliary basis.
            with_df (DF, optional): Existing DF object to attach directly.
                With None, create one with this driver's logging and memory
                settings.

        Returns:
            KRADCBase: This instance, for chained configuration calls.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> mykradcbase.density_fit(with_df=kmf.with_df) is mykradcbase
            True
            >>> mykradcbase.with_df is kmf.with_df
            True
        """
        if with_df is None:
            self.with_df = df.DF(self.cell, self.kpts)
            self.with_df.max_memory = self.max_memory
            self.with_df.stdout = self.stdout
            self.with_df.verbose = self.verbose
            if auxbasis is None:
                self.with_df.auxbasis = self._scf.with_df.auxbasis
            else:
                self.with_df.auxbasis = auxbasis
        else:
            self.with_df = with_df
        return self

    def _make_rdm1(self, root=None, kptlist=None, K_idx=None, if_ss=False):
        r"""Build active-space one-particle densities for saved charged roots.

        Copy and metric-normalize the saved eigenvectors before contracting
        them. Use make_rdm1() to restore frozen MOs or transform
        these active MO densities to the AO basis.

        Args:
            root (sequence[sequence[int]]): Root indices for each requested
                sector. Although the signature allows None, callers must
                provide the index lists; the driver prepares defaults.
            kptlist (sequence[int]): Sectors in the order used by saved U.
            K_idx (sequence[int]): Sectors to return, in the requested order.
                kptlist and K_idx must be supplied to this low-level method.
            if_ss (bool): Add an extra reference-density contribution for the
                state-specific/state-averaged FNO construction.

        Returns:
            list[ndarray]: One entry per requested sector, each with shape
            (number_of_requested_roots, nkpts, nmo, nmo). The MO axes retain
            active padding. No frozen-orbital restoration is performed here.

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
            >>> densities = mykradcip._make_rdm1([[0]], [0], [0])
            >>> np.shape(densities)
            (1, 1, 2, 2, 2)
            >>> round(float(
            ...     np.trace(densities[0][0], axis1=1, axis2=2).real.mean()
            ... ), 6)
            1.5
        """
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)

        rdm1 = []

        # Normalize each sector once before contracting the selected roots.
        for kpt, kshift in enumerate(K_idx):
            k = kptlist.index(kshift)
            U = np.array(self.U[k]).T.copy()
            U = self.renormalize_eigenvectors(kshift, U, self.U.shape[1])
            rdm1_k = []
            for i in root[kpt]:
                rdm1_k.append(self.make_rdm1_eigenvectors(
                    U[:, i], U[:, i], kshift, if_ss))
            rdm1_k = np.stack(rdm1_k, axis=0)
            rdm1.append(rdm1_k)
        cput0 = log.timer_debug1('completed OPDM calculation', *cput0)
        return rdm1

    def make_rdm1(self, kptlist=None, root=None, K_idx=None,
                  with_frozen=True, ao_repr=False, if_ss=False):
        r"""Build charged-state one-particle densities after an IP/EA run.

        Args:
            kptlist (sequence[int], optional): Momentum sectors represented in
                saved U, in their original order. None uses the last kernel
                run.
            root (sequence[sequence[int]], optional): Root indices requested
                for each selected sector. With None, include all roots.
            K_idx (sequence[int], optional): Sectors to return; defaults to
                kptlist. Root counts may differ between selected sectors.
            with_frozen (bool): Restore frozen MOs and their occupied density.
            ao_repr (bool): Return AO matrices instead of padded active MO
                matrices (or full MO matrices when frozen MOs are restored).
            if_ss (bool): Include an additional reference-density contribution.

        Returns:
            list[ndarray] or ndarray: Densities with axes (sector, root, k, p,
            q). The final two dimensions are nao in AO representation,
            otherwise the corresponding active/full MO count. Neutral
            transition densities are available separately as X.

        Raises:
            ValueError: Saved roots are missing or the sector or root selection
                is invalid.
            NotImplementedError: State densities require an IP or EA solver.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCIP
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcip = KRADCIP(kmf)
            >>> excitation_results = mykradcip.kernel(1, kptlist=[0])
            >>> density = mykradcip.make_rdm1([0], root=[[0]], K_idx=[0])
            >>> np.shape(density)
            (1, 1, 2, 2, 2)
        """
        if not isinstance(self, _KRADCCharged):
            raise NotImplementedError(
                'State densities are available for IP/EA; '
                'EE transition densities are stored in X.')
        if self.U is None:
            raise ValueError('Run kernel() before requesting a state density.')
        # Resolve sector and root indices against the saved Davidson results.
        if kptlist is None:
            kptlist = self._kptlist
        kptlist = list(kptlist)
        K_idx = kptlist if K_idx is None else list(K_idx)
        if root is None:
            root = [list(range(self.U.shape[1])) for kshift in K_idx]
        if len(root) != len(K_idx):
            raise ValueError(
                'Supply one root list per selected momentum sector.')
        if any(kshift not in kptlist for kshift in K_idx):
            raise ValueError('Density sectors must be present in kptlist.')
        if any(len(roots) == 0 or any(not isinstance(i, (int, np.integer))
                               or not 0 <= i < self.U.shape[1] for i in roots)
               for roots in root):
            raise ValueError(
                'Root lists must contain valid saved root indices.')
        densities = self._make_rdm1(root, kptlist, K_idx, if_ss)
        # Restore frozen occupations before transforming to the AO basis.
        if with_frozen and self.frozen is not None:
            nmo = max(len(occ) for occ in self.mo_occ)
            mask = get_frozen_mask(self)
            active_indices = padding_k_idx(self, kind='joint')
            restored = []
            for sector_density in densities:
                dm = np.zeros((len(sector_density), self.nkpts, nmo, nmo),
                              dtype=sector_density.dtype)
                for kpt in range(self.nkpts):
                    occupied = np.flatnonzero(np.asarray(self.mo_occ[kpt]) > 0)
                    dm[:, kpt, occupied, occupied] = 4 if if_ss else 2
                    mo_indices = np.flatnonzero(mask[kpt])
                    padded = active_indices[kpt]
                    dm[:, kpt, mo_indices[:, None], mo_indices] = (
                        sector_density[:, kpt, padded[:, None], padded])
                restored.append(dm)
            densities = restored
            if ao_repr:
                coefficients = np.zeros((self.nkpts,
                                         self.mo_coeff[0].shape[0], nmo),
                                        dtype=np.result_type(*self.mo_coeff))
                for kpt, coeff in enumerate(self.mo_coeff):
                    coefficients[kpt, :, :coeff.shape[1]] = coeff
        elif ao_repr:
            coefficients = padded_mo_coeff(self, self.mo_coeff)
        if ao_repr:
            densities = [einsum('kpI,SkIJ,kqJ->Skpq', coefficients, dm,
                                np.asarray(coefficients).conj())
                         for dm in densities]
        # Stack sectors with equal root counts. Ragged selections stay lists.
        if len({len(dm) for dm in densities}) == 1:
            return np.asarray(densities)
        return densities

    @property
    def chunk_size(self):
        r"""Get the cached number of orbitals reconstructed per integral chunk.

        Returns:
            int: Explicitly assigned positive size, or an automatic estimate
            based on active virtual count, element size and remaining memory.
            The automatic estimate is cached until orbital data are
            invalidated;
            assign None to request a new estimate. A manual size is not clamped
            here, although consumers clamp it to the relevant orbital
            dimension.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> print(mykradcbase.chunk_size)
            1
            >>> mykradcbase.chunk_size = 2
            >>> mykradcbase.chunk_size
            2
        """
        if self._chunk_size is None:
            self._chunk_size = kadc_ao2mo.chunk_size(self)
        return self._chunk_size

    @chunk_size.setter
    def chunk_size(self, value):
        r"""Set a manual integral chunk size or restore automatic estimation.

        Args:
            value (int or None): Positive orbital count, or None to clear the
                cached estimate and mark subsequent estimates as automatic.

        Returns:
            None: Update the cached size and its manual/automatic flag. Manual
            choices survive orbital-cache invalidation.

        Raises:
            ValueError: value is nonintegral or less than one.

        Examples:
            Set ``solver.chunk_size = 1`` to transform one orbital per batch.
        """
        if value is not None and (not isinstance(value, (int, np.integer))
                                  or value < 1):
            raise ValueError('chunk_size must be a positive integer or None.')
        self._chunk_size = value
        self._chunk_size_manual = value is not None

    @property
    def nkpts(self):
        r"""Return the number of k points in the current reference mesh.

        Returns:
            int: len(kpts). This property reflects a changed mesh immediately;
            cached orbital and momentum data still need invalidation after
            changes.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> mykradcbase.nkpts
            2
        """
        return len(self.kpts)

    @property
    def nocc(self):
        r"""Return the padded active occupied count used by tensor storage.

        Returns:
            int or numpy.integer: KMP2 occupied dimension after frozen-orbital
            exclusion, normally
            the maximum active occupied count across the mesh. Padding
            represents
            k points with fewer active occupied MOs. See get_nocc() for per-k
            counts.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> int(mykradcbase.nocc)
            1
        """
        self._ensure_reference()
        return self.get_nocc()

    @property
    def nmo(self):
        r"""Return the padded active MO dimension used by ADC tensor storage.

        Returns:
            int or numpy.integer: KMP2 active MO dimension, including padding
            needed for both
            occupied and virtual spaces across k points. Frozen orbitals are
            excluded. This dimension may be smaller than the AO basis
            dimension.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> int(mykradcbase.nmo)
            2
        """
        self._ensure_reference()
        return self.get_nmo()

    @property
    def nvir(self):
        r"""Return the padded active virtual dimension.

        Returns:
            int or numpy.integer: nmo - nocc, excluding frozen virtual orbitals
            and including any
            padding required to represent the full mesh with common tensor
            shapes.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> int(mykradcbase.nvir)
            1
        """
        return self.nmo - self.nocc

    @property
    def singles_shape(self):
        r"""Describe the sector singles block before C-order flattening.

        Returns:
            tuple[int]: The shape supplied by a concrete IP, EA or EE class.

        Raises:
            NotImplementedError: A reference-only KRADCBase has no sector.

        Examples:
            Reshape the singles part of a sector vector with
            ``vector[:solver.n_singles].reshape(solver.singles_shape)``.
        """
        raise NotImplementedError('Choose KRADCIP, KRADCEA or KRADCEE.')

    @property
    def n_singles(self):
        r"""Return the number of entries in the sector singles block.

        Returns:
            int: Product of singles_shape, including active-space padding.

        Examples:
            The singles part of a trial vector is
            ``vector[:solver.n_singles]``.
        """
        return int(np.prod(self.singles_shape))

    @property
    def n_doubles(self):
        r"""Return the number of entries in the sector doubles block.

        Returns:
            int: Product of doubles_shape, including active-space padding.

        Examples:
            Allocate a flat doubles vector with ``np.zeros(solver.n_doubles)``.
        """
        return int(np.prod(self.doubles_shape))

    @property
    def doubles_shape(self):
        r"""Describe the sector doubles block before C-order flattening.

        Returns:
            tuple[int]: Shape supplied by a concrete IP, EA or EE class.

        Raises:
            NotImplementedError: A reference-only KRADCBase has no sector.

        Examples:
            Reshape ``vector[solver.n_singles:]`` to ``solver.doubles_shape``
            to recover the momentum and orbital axes.
        """
        raise NotImplementedError('Choose KRADCIP, KRADCEA or KRADCEE.')

    @property
    def padded_coeff(self):
        r"""Get active MO coefficients in the common padded k-point layout.

        Returns:
            ndarray: Cached coefficients, shape (nkpts, nao, nmo), with
            occupied
            columns before virtual columns. Frozen MOs are excluded and padding
            columns are zero. The returned object is shared with integral
            contexts.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> mykradcbase.padded_coeff.shape
            (2, 2, 2)
        """
        return self._pad_orbitals()[0]

    @property
    def e_occ(self):
        r"""Get cached active occupied orbital energies in Hartree.

        Returns:
            ndarray: Shape (nkpts, nocc), using the same padding/orbital
            ordering
            as padded_coeff. Amplitude routines combine these energies with
            padding masks when forming orbital-energy denominators.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> mykradcbase.e_occ.shape
            (2, 1)
        """
        return self._pad_orbitals()[1]

    @property
    def e_vir(self):
        r"""Get cached active virtual orbital energies in Hartree.

        Returns:
            ndarray: Shape (nkpts, nvir), corresponding to padded_coeff's
            columns
            nocc onward. Padding masks distinguish physical virtual entries
            from
            placeholders when constructing amplitude denominators.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc.kadc_rhf import KRADCBase
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradcbase = KRADCBase(kmf)
            >>> mykradcbase.e_vir.shape
            (2, 1)
        """
        return self._pad_orbitals()[2]

    make_ref_rdm1 = make_ref_rdm1

    get_nocc = get_nocc

    get_nmo = get_nmo


class _KRADCCharged(KRADCBase):
    """Shared kernel conventions for electron attachment and removal.

    Methods:
        Inherits kernel and get_properties from KRADCBase.
    """

    _strength_label = 'Spec factor'

    def _root_properties(self, kshift, U, nroots, energies):
        """Project normalized charged roots onto transition orbitals.

        Return spin-summed pole strengths and orbital-by-root amplitudes.
        """
        T = self.get_trans_moments(kshift)
        X = T @ self.renormalize_eigenvectors(kshift, U, nroots)
        return 2.0 * einsum('pi,pi->i', X.conj(), X).real, X

    def _shared_imds(self, eris):
        """Build the singles intermediate shared by all charged k sectors."""
        return self.get_imds(eris)

    def _transition_shape(self, nroots):
        """Return the orbital-by-root shape of the charged amplitudes."""
        return (self.nmo, nroots)

    def _prepare_root_vectors(self, kshift, roots):
        """Copy root columns for in-place property normalization."""
        # Charged properties normalize in place. Preserve the Davidson roots.
        return roots.T.copy() if self.compute_properties else None
