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

r"""Restricted ADC reference, orbital padding and ground-state amplitudes.

KADCBase in kadc_driver owns the spin-independent workflow. KRADCBase
binds the restricted reference. IP, EA and EE inherit directly from it.
They bind the vector utilities below and define their own spin metrics,
Hamiltonians and transition operators.

Ground-state correlation energies are in Hartree per primitive cell.
Excitation roots are in Hartree and follow the selected kptlist.
Active coefficients and amplitudes use KMP2
padding to accommodate unequal orbital counts across the k mesh.

Each numerical example includes imports and builds its own two-k-point
helium reference ``kmf``. Ground amplitudes are
stored on the driver rather than returned by kernel_gs().
"""
from types import SimpleNamespace
import copy

import numpy as np
from scipy.linalg import eigh

from pyscf import lib
from pyscf.lib import logger
from pyscf.lib.parameters import LOOSE_ZERO_TOL
from pyscf.pbc import df, gto, scf
from pyscf.pbc.adc import kadc_amplitudes, kadc_ao2mo
from pyscf.pbc.adc.kadc_driver import KADCBase
from pyscf.pbc.adc.kadc_rdm import make_ref_rdm1
from pyscf.pbc.adc.kadc_logging import log_table
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import (
    _add_padding,
    get_frozen_mask,
    get_nmo,
    get_nocc,
)
from pyscf.pbc.scf.hf import INVALID_ORBITAL_ENERGY


# Integrals use chemists' notation except for vvvv. The momentum signs
# are (+, -, +, -) for oovv and (+, +, -, -) for doubles amplitudes.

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
            energy = np.asarray(myadc.mo_energy[kpt])
            valid_k = energy != INVALID_ORBITAL_ENERGY
        else:
            valid_k = np.ones(frz_vir.size, dtype=bool)
        nocc_fr.append(np.count_nonzero(frz_occ))
        nocc_ar.append(np.count_nonzero(act_occ))
        nvir_ar.append(np.count_nonzero(act_vir))
        nvir_fr.append(np.count_nonzero(frz_vir & valid_k))
        nremoved.append(np.count_nonzero(~valid_k))
    return (np.array(nocc_fr), np.array(nocc_ar),
            np.array(nvir_ar), np.array(nvir_fr), np.array(nremoved))


class KRADCBase(KADCBase):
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
            clearing root results and caches. Shared scratch arrays remain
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
        converged: Boolean array matching E, one flag per root and sector.
        nworkers (int or None): Upper bound on IP, EA or EE processes.
            None uses the current PySCF thread budget, subject to memory
            and scratch availability. Set 1 to force serial execution.
        tensor_backend (str): Contraction engine for batched kernels.
            Use 'numpy' (default) or 'opt_einsum' if installed.
        momentum_chunk_size (int or None): Upper limit on the number of
            momentum assignments in one response contraction batch.
        checkpoint_dir (path or None): Opt in to saving converged sectors.
            Restart still prepares the ground state and checks its data.
        compute_properties (bool): Compute P and X after diagonalization.
        approx_trans_moments (bool): Omit selected higher-order transition
            amplitudes (default True). Set False for a comparison with the
            default full transition moments of molecular RADC-EE.
        integral_backend (str): ``auto``, ``incore``, ``outcore`` or
            ``density_fit``.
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
        compute_amplitudes: Store t1, t2 and the ladder intermediate.
        correlation_energy: Contract doubles with integrals and store the
            correlation energy.
        kernel_gs: Compute and store reference amplitudes and
            correlation energy.
        density_fit: Attach a density-fitting object for subsequent
            transformations.
        make_ref_rdm1: Build the reference one-particle density matrix.
        get_nocc, get_nmo: Count active occupied and total orbitals.

    Examples:
        Two k points for a helium crystal with two s basis functions per
        atom. The lattice length is in Angstrom (PySCF's default unit):

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCBase, KRADCEE, KRADCEA
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradcbase = KRADCBase(kmf)
        >>> e_corr = mykradcbase.kernel_gs()
        >>> round(e_corr, 8)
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

    _keys = KADCBase._keys | {
        'khelper', 'exxdiv', 'frozen', 'mo_coeff', 'mo_occ', 'mo_energy',
        'scf_energy', 't1', 't2', 'incore_complete', 'approx_trans_moments',
        'integral_backend', 'chunk_size', 'keep_exxdiv', 'with_df', 'naux',
        'if_heri_eris', 'eris', 'if_naf', 'thresh_naf', 'if_corr',
        'imds',
    }
    _adc_types = 'KRADCIP, KRADCEA or KRADCEE'
    incore_complete = False
    approx_trans_moments = True
    keep_exxdiv = False
    if_heri_eris = False
    if_naf = False
    if_corr = True

    # Only common reference data survive an ADC type change.
    _reference_keys = _keys - {'E', 'U', 'X', 'P', 'converged',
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
            root results and caches, and shares the amplitude-storage owner
            to keep scratch arrays alive without retaining the source solver.
            Mutable reference bookkeeping is copied independently.

        Examples:
            Construct from a Cell and change ADC type without running SCF.
            The lattice length below is in Angstrom:

            >>> import numpy as np
            >>> from pyscf.pbc import gto
            >>> from pyscf.pbc.adc import KRADCEE, KRADCEA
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
        # Both construction paths start with empty orbital and momentum caches.
        self._padded_orbitals = None
        self._set_results()

    def _init_from_scf(self, mf, frozen, mo_coeff, mo_occ, mo_energy, kpts):
        """Bind a cell or KRHF reference without running SCF.

        Args:
            mf: Periodic cell or k-point SCF object. Other KSCF references
                are converted with to_rhf() before binding the orbitals.
            frozen: Orbitals excluded from correlation.
            mo_coeff: Optional restricted orbital coefficients by k point.
            mo_occ: Optional occupations in the same orbital order.
            mo_energy: Optional orbital energies in Hartree.
            kpts: Mesh coordinates for a cell. An SCF object owns its mesh.
        """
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

        self._init_solver_settings('adc_kadc_RADC_')
        self._nocc = self._nmo = self._nvir = None
        self.t1 = self.t2 = self.e_corr = None
        self._chunk_size = None
        self._chunk_size_manual = False
        self.imds = SimpleNamespace()
        self.naux = None
        self.thresh_naf = 1e-2
        self.eris = None
        self.integral_backend = 'auto'

    def _init_from_adc(self, mf, frozen, mo_coeff, mo_occ, mo_energy, kpts):
        """Share a reference unless the new driver overrides its orbitals."""
        if kpts is not None:
            raise ValueError(
                'Supply kpts only with a Cell; an ADC object inherits '
                'the k-point mesh of its reference.')
        # Share the reference arrays and copy per-solver bookkeeping below.
        missing = object()
        for key in self._reference_keys:
            value = getattr(mf, key, missing)
            if value is not missing and value is not getattr(
                    type(self), key, missing):
                setattr(self, key, value)
        for key in ('_scf', '_nocc', '_nmo', '_nvir', '_chunk_size',
                    '_chunk_size_manual', 'stdout', 'verbose', 'max_memory'):
            setattr(self, key, getattr(mf, key))
        self.imds = copy.copy(mf.imds)
        self.frozen = copy.deepcopy(mf.frozen)
        self._amp_storage = getattr(mf, '_amp_storage', None)

        overrides = {'frozen': frozen, 'mo_coeff': mo_coeff,
                     'mo_occ': mo_occ, 'mo_energy': mo_energy}
        if any(value is not None for value in overrides.values()):
            for key, value in overrides.items():
                if value is not None:
                    setattr(self, key, value)
            self.t1 = self.t2 = self.e_corr = None
            self.imds = SimpleNamespace()
            self._nocc = self._nmo = self._nvir = None

    def dump_flags(self, verbose=None):
        r"""Log the concrete solver class, ADC order and Davidson settings.

        Args:
            verbose (int, optional): Logging level; None uses self.verbose.

        Returns:
            KRADCBase: This object, for PySCF method chaining.

        Examples:
            For an initialized ADC solver, call ``solver.dump_flags()``.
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

    # SCF orbitals and the padded active space
    def _ensure_scf(self):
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

    get_nocc = get_nocc
    get_nmo = get_nmo

    @property
    def nocc(self):
        """Padded active occupied dimension.

        Use get_nocc(per_kpoint=True) for counts before padding.
        """
        self._ensure_scf()
        return self.get_nocc()

    @property
    def nvir(self):
        """Padded active virtual dimension, equal to nmo minus nocc."""
        return self.nmo - self.nocc

    @property
    def nmo(self):
        """Active MO dimension including occupied and virtual padding.

        Use get_nmo(per_kpoint=True) for unpadded counts.
        """
        self._ensure_scf()
        return self.get_nmo()

    def _invalidate_orbitals(self):
        r"""Discard cached padding and any automatically estimated chunk size.

        Returns:
            None: The next orbital-property access rebuilds active padding, and
            the next automatic chunk_size access estimates memory again. A
            manual chunk choice is retained. This helper does not recompute
            amplitudes, invalidate an external integral container, or clear
            solver momentum maps.
        """
        self._padded_orbitals = None
        if not self._chunk_size_manual:
            self._chunk_size = None

    def _pad_orbitals(self):
        r"""Construct or reuse active-space coefficients and energies with KMP2
        padding.

        Returns:
            tuple[ndarray, ndarray, ndarray]: Cached (coefficients, occupied
            energies, virtual energies), shaped (nkpts, nao, nmo), (nkpts,
            nocc) and (nkpts, nvir). Energies are in Hartree. Arrays are shared
            cached objects; changing reference orbitals requires
            _invalidate_orbitals() before a fresh padding pass.
        """
        self._ensure_scf()
        if self._padded_orbitals is None:
            coeff, energy = _add_padding(self, self.mo_coeff, self.mo_energy)
            energy = np.asarray(energy)
            self._padded_orbitals = (coeff, energy[:, :self.nocc],
                                    energy[:, self.nocc:])
        return self._padded_orbitals

    @property
    def padded_coeff(self):
        """Cached active MO coefficients with zero columns for padding.

        Axes are (nkpts, nao, nmo). Treat the result as read-only.
        """
        return self._pad_orbitals()[0]

    @property
    def e_occ(self):
        """Cached occupied energies in Hartree, shape (nkpts, nocc)."""
        return self._pad_orbitals()[1]

    @property
    def e_vir(self):
        """Cached virtual energies in Hartree, shape (nkpts, nvir)."""
        return self._pad_orbitals()[2]

    def _dump_orbital_info(self):
        r"""Log the active, frozen and removed orbital counts for each k point.

        Returns:
            None: Write a common INFO table using orbital_number_lists() and
            log_table(). Also log explicit per-k frozen-index lists when
            present. The table reports removed FNO orbitals separately from
            frozen virtuals and follows the driver's stdout/verbosity settings.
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

    # Ground-state integrals, amplitudes and energies
    @property
    def _needs_t2_2(self):
        """Whether reference or transition terms need second-order doubles."""
        return (self.method == 'adc(3)' or
                (self.method == 'adc(2)-x' and not self.approx_trans_moments))

    @property
    def _needs_vvvv(self):
        """Include virtual ladders for doubles or explicit ERI retention."""
        return self.if_heri_eris or self._needs_t2_2

    ao2mo = kadc_ao2mo.ao2mo
    compute_amplitudes = kadc_amplitudes.compute_amplitudes
    correlation_energy = kadc_amplitudes.correlation_energy
    _contract_ladder = kadc_amplitudes._contract_ladder

    def _prepare_ground_state(self, eris=None):
        r"""Prepare SCF orbitals, MO integrals and the correlated ground state.

        Args:
            eris (_ChemistsERIs, optional): Existing active-space integrals.
                With None, transform using ao2mo() after invalidating cached
                padding.

        Returns:
            _ChemistsERIs: Integral container used for the amplitude and energy
            calculation. Store amplitudes in t1/t2 and the per-cell Hartree
            energy in e_corr. If if_heri_eris is True, also retain the
            container as eris. Reuse it for the excited-state calculation.
        """
        self._ensure_scf()
        self._invalidate_orbitals()
        if self.mo_coeff is None or self.mo_occ is None:
            raise ValueError('MO coefficients and occupations are required.')
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self._dump_orbital_info()
        # Use the same MO integrals for amplitudes and correlation energy.
        if eris is None:
            eris = self.ao2mo()
        self.compute_amplitudes(eris)
        self.correlation_energy(eris)
        logger.note(self, 'MP%s correlation energy per cell (Eh) = %.8f',
                    self.method[4], self.e_corr)
        if self.if_heri_eris:
            self.eris = eris
        return eris

    def kernel_gs(self, eris=None):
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
            >>> round(mykradcbase.kernel_gs(), 8)
            -0.00416766
            >>> mykradcbase.t2[0].shape
            (2, 2, 2, 1, 1, 1, 1)
        """
        started = logger.process_clock(), logger.perf_counter()
        self.dump_flags()
        self._prepare_ground_state(eris)
        logger.timer(self, 'ground-state ADC', *started)
        return self.e_corr

    make_ref_rdm1 = make_ref_rdm1

    # Density fitting and storage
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

    @property
    def chunk_size(self):
        """Orbital slice size for memory-bounded contractions.

        Set a positive integer to override the memory estimate or None
        to restore automatic sizing.
        """
        if self._chunk_size is None:
            self._chunk_size = kadc_ao2mo.chunk_size(self)
        return self._chunk_size

    @chunk_size.setter
    def chunk_size(self, value):
        """Orbital slice size for memory-bounded contractions.

        Set a positive integer to override the memory estimate or None
        to restore automatic sizing.
        """
        if value is not None and (not isinstance(value, (int, np.integer))
                                  or value < 1):
            raise ValueError('chunk_size must be a positive integer or None.')
        self._chunk_size = value
        self._chunk_size_manual = value is not None

    # Solver data and worker configuration
    @property
    def _result_dtype(self):
        """Infer the root and transition dtype from first-order doubles."""
        return np.result_type(self.t2[0])

    @property
    def _parallel_backend(self):
        """Load the restricted worker backend only when needed."""
        # Workers run kadc_parallel with -m, so avoid importing it early.
        from pyscf.pbc.adc import kadc_parallel
        return kadc_parallel

    _worker_options = ()

    def _prepare_worker_arrays(self, arrays):
        """Optionally pack additional blocks before sharing worker arrays."""

    _close_amp_scratch = kadc_amplitudes._close_amp_scratch

    def __del__(self):
        """Release the reference to amplitude scratch storage."""
        self._close_amp_scratch()


# Vector and Davidson operations bound by the excitation classes.
@property
def n_singles(self):
    """Number of packed singles entries, including padding."""
    return int(np.prod(self.singles_shape))


@property
def n_doubles(self):
    """Number of packed doubles entries, including padding."""
    return int(np.prod(self.doubles_shape))


def vector_size(self):
    """Number of entries in a packed singles-then-doubles vector."""
    return self.n_singles + self.n_doubles


def renormalize_eigenvectors(self, kshift, U, nroots=None):
    r"""Normalize charged eigenvectors in the spin-adapted ADC metric.

    For IP and EA the metric is :math:`U_1^\dagger U_1+2U_2^\dagger U_2
    -U_2^\dagger P U_2`, where P exchanges the two
    holes (IP) or particles (EA), including their k indices. EE calls
    this routine on a copy with its own singlet overlap.

    Args:
        kshift (int): Momentum sector fixing the exchange partner.
        U (ndarray): Writable floating or complex eigenvectors of shape
            (vector_size(), nroots). Columns must have nonzero metric norm.
            This routine scales U in place.
        nroots (int, optional): Column count. Defaults to self.nroots.

    Returns:
        ndarray: Normalized columns reshaped to (vector_size(), nroots).
        The result shares the mutated input data.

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
        >>> vectors = np.zeros((mykradcip.vector_size(), 1), dtype=complex)
        >>> vectors[0, 0] = 2
        >>> normalized = mykradcip.renormalize_eigenvectors(0, vectors, 1)
        >>> float(abs(normalized[0, 0]))
        1.0
    """
    if nroots is None:
        nroots = self.nroots
    if U.shape != (self.vector_size(), nroots):
        raise ValueError(
            'Eigenvectors must have shape (vector_size, nroots).')
    for column in U.T:
        norm_sq = self._metric_overlap(kshift, column, column).real
        if norm_sq <= LOOSE_ZERO_TOL:
            raise ValueError('Cannot normalize a zero-norm ADC vector.')
        column /= np.sqrt(norm_sq)
    return U


def resolve_degenerate_poles(adc, kshift, energies, vectors, amplitudes):
    """Choose metric-orthonormal roots ordered by decreasing strength.

    Davidson can return nonorthogonal right eigenvectors inside a
    degenerate eigenspace. Diagonalize the transition overlap in the
    small root space using the charged metric as its Gram matrix.
    This fixes a reproducible strength convention within a complete
    multiplet. Rotate both the states and their transition amplitudes.
    """
    if energies is None:
        return
    energies = np.asarray(energies)
    if energies.shape != (vectors.shape[1],):
        raise ValueError('Expected one energy per root.')
    # Only rotate numerical degeneracies, never use the much looser
    # Davidson convergence threshold to merge nearby physical poles.
    start = 0
    while start < len(energies):
        stop = start + 1
        while (stop < len(energies) and
               abs(energies[stop] - energies[start]) <= 1e-10):
            stop += 1
        if stop - start > 1:
            roots = vectors[:, start:stop]
            poles = amplitudes[:, start:stop]
            gram = np.array([
                [adc._metric_overlap(kshift, u, v) for v in roots.T]
                for u in roots.T])
            _, rotation = eigh(poles.conj().T @ poles, gram)
            rotation = rotation[:, ::-1]
            roots[:] = roots @ rotation
            poles[:] = poles @ rotation
        start = stop

def estimate_worker_memory(self, itemsize):
    """Reserve space for charged momentum batches of four-index ERIs."""
    return itemsize * self.nkpts**2 * self.nmo**4


def _project_guess(self, vector, kshift):
    """Remove frozen and padded orbitals from a restricted trial vector."""
    split = self.n_singles
    singles = vector[:split]
    doubles = vector[split:].reshape(self.doubles_shape)
    singles, doubles = self._mask_frozen(singles, doubles, kshift,
                                         const=0.0)
    vector[:split] = singles
    vector[split:] = doubles.ravel()


def gen_matvec(self, kshift, imds=None, eris=None):
    r"""Prepare an IP or EA action and diagonal from the same MO integrals.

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


def get_shared_imds(self, eris):
    """Build the singles intermediate shared by all charged k sectors.

    Args:
        eris: MO integrals for the active restricted reference.

    Returns:
        ndarray: All 1h-1h (IP) or 1p-1p (EA) blocks indexed by external
        momentum. Each sector selects its own block before iteration.
    """
    return self.get_imds(eris)


def _transition_shape(self, nroots):
    """Return the orbital-by-root shape of the charged amplitudes."""
    return (self.nmo, nroots)


def _root_columns(self, kshift, roots):
    """Expose writable columns so saved roots match their pole strengths.

    Without properties, keep the original Davidson vectors. With
    properties, preserve the normalized basis chosen for degenerate
    roots in both the stored vectors and spectroscopic amplitudes.
    """
    return roots.T if self.compute_properties else None
