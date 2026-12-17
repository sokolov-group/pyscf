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

"""Restricted periodic ADC reference and IP, EA and EE solvers."""

import copy
import shutil
from itertools import product
from types import SimpleNamespace

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc import df, gto, scf
from pyscf.pbc.adc import (
    kadc_amplitudes,
    kadc_ao2mo,
    kadc_rhf_lib,
    kadc_rhf_properties,
    kadc_rhf_terms,
)
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs, orbital_number_lists
from pyscf.pbc.adc.kadc_driver import KADCBase, log_table
from pyscf.pbc.adc.kadc_rhf_lib import einsum
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import (
    _add_padding,
    get_nmo,
    get_nocc,
)
from pyscf.pbc.scf.hf import INVALID_ORBITAL_ENERGY


class KRADCBase(KADCBase):
    """Restricted periodic reference and shared ADC machinery.

    Pass a KRHF, Cell or another KRADCBase. A Cell runs
    density-fitted KRHF on demand, at Gamma unless kpts is
    supplied. Frozen orbitals follow the KMP2 convention.
    """

    _keys = KADCBase._keys | {
        'khelper', 'exxdiv', 'frozen', 'mo_coeff', 'mo_occ', 'mo_energy',
        'scf_energy', 't1', 't2', 'incore_complete', 'approx_trans_moments',
        'integral_backend', 'chunk_size', 'keep_exxdiv', 'with_df', 'naux',
        'if_heri_eris', 'eris', 'if_naf', 'thresh_naf', 'if_corr',
        'imds',
    }
    _adc_types = 'KRADCIP, KRADCEA or KRADCEE'
    tensor_backend = staticmethod(einsum)
    incore_complete = False
    approx_trans_moments = True
    keep_exxdiv = False
    if_heri_eris = False
    if_naf = False
    if_corr = True
    _extended_virtual_ladder = False

    # Only common reference data survive an ADC type change.
    _reference_keys = _keys - {'E', 'U', 'X', 'P', 'converged',
                               'chunk_size'}

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None,
                 mo_energy=None, kpts=None):
        """Initialize the reference and clear cached results."""
        if isinstance(mf, KRADCBase):
            self._init_from_adc(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
        else:
            self._init_from_scf(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
        # Both construction paths start with fresh orbital and result state.
        self._padded_orbitals = None
        self._kptlist = None
        self.E = self.U = self.P = self.X = self.converged = None

    def _init_from_scf(self, mf, frozen, mo_coeff, mo_occ, mo_energy, kpts):
        """Bind the restricted reference and orbital overrides."""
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
        return (self.if_heri_eris or self._needs_t2_2
                or (self._extended_virtual_ladder
                    and self.method == 'adc(2)-x'))

    ao2mo = kadc_ao2mo.ao2mo
    compute_amplitudes = kadc_amplitudes.compute_amplitudes
    correlation_energy = kadc_amplitudes.correlation_energy
    _contract_ladder = kadc_amplitudes._contract_ladder

    def _compute_amplitudes_and_energy(self, eris=None):
        """Prepare the restricted amplitudes and correlation energy."""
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

    make_ref_rdm1 = kadc_rhf_properties.make_ref_rdm1

    # Density fitting and storage
    def density_fit(self, auxbasis=None, with_df=None):
        """Return a copy with the requested density fitting."""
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

    # Packed vectors and solver data
    n_singles = kadc_rhf_lib.n_singles
    n_doubles = kadc_rhf_lib.n_doubles
    vector_size = kadc_rhf_lib.vector_size
    renormalize_eigenvectors = kadc_rhf_lib.renormalize_eigenvectors

    def _transition_shape(self, nroots):
        """Resolve the root axis of the solver's transition layout."""
        return tuple(nroots if size is None else size
                     for size in self._transition_axes)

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


class KRADCIP(KRADCBase):
    """Ionization ADC in the 1h and 2h1p basis for a KRHF reference."""

    # Shared by IP and EA. The sign fixes the charged energy convention.
    _charged_sign = -1
    _strength_label = 'Spec factor'

    gen_matvec = kadc_rhf_lib.charged_matrix_action
    matvec = kadc_rhf_lib.charged_matvec
    _mask_frozen = kadc_rhf_lib.mask_charged_padding
    _project_guess = kadc_rhf_lib.project_charged_guess
    _metric_overlap = kadc_rhf_lib.charged_metric_overlap

    make_rdm1 = kadc_rhf_properties.make_rdm1
    make_rdm1_eigenvectors = kadc_rhf_properties.make_rdm1_eigenvectors
    get_properties = kadc_rhf_properties.charged_properties
    get_trans_moments = kadc_rhf_properties.charged_transition_moments
    _transition_axes = kadc_rhf_properties.charged_transition_axes
    _root_columns = kadc_rhf_properties.charged_root_columns

    # IP-specific matrix and transition terms.
    _add_second_order_singles = kadc_rhf_terms.add_ip_singles_second_order
    _add_third_order_singles = kadc_rhf_terms.add_ip_singles_third_order
    _apply_adc2_terms = staticmethod(kadc_rhf_terms.apply_ip_adc2_terms)
    _apply_doubles_interaction = staticmethod(
        kadc_rhf_terms.apply_ip_doubles_interaction)
    _apply_third_order_coupling = staticmethod(
        kadc_rhf_terms.apply_ip_third_order_coupling)
    _streamed_matrix_terms = staticmethod(
        kadc_rhf_terms.apply_ip_streamed_terms)
    get_trans_moments_orbital = kadc_rhf_terms.ip_transition_orbital
    _add_state_density = kadc_rhf_properties.add_ip_density

    def get_imds(self, eris=None, kshift=0):
        """Build the 1h block for every k point before the removal sign."""
        if eris is None:
            eris = self.ao2mo()
        singles = np.zeros((self.nkpts, self.nocc, self.nocc),
                           dtype=self.padded_coeff.dtype)
        diagonal = np.arange(self.nocc)
        singles[:, diagonal, diagonal] = self.e_occ
        self._add_second_order_singles(eris, singles)
        if self.method == 'adc(3)':
            self._add_third_order_singles(eris, singles)
        return singles

    def get_shared_imds(self, eris):
        """Build the IP singles blocks once for the requested sectors."""
        return self.get_imds(eris)

    def get_diag(self, kshift, imds=None, eris=None):
        """Build the IP Davidson preconditioner in the 1h, 2h1p basis."""
        if imds is None:
            imds = self.get_imds(eris=eris)
        e_occ, e_vir = self.e_occ, self.e_vir
        dtype = np.result_type(imds, e_occ, e_vir)
        n_singles, n_doubles = self.n_singles, self.n_doubles
        diagonal = np.empty(n_singles + n_doubles, dtype=dtype)
        # Keep real orbital gaps at the output precision for complex singles.
        energy_dtype = np.result_type(e_occ, e_vir, diagonal.real.dtype)
        singles = diagonal[:n_singles]
        doubles = diagonal[n_singles:].reshape(self.doubles_shape)
        np.negative(np.diagonal(imds[kshift]), out=singles, dtype=dtype)
        # At each particle momentum, pair every hole with its partner.
        partners = self.khelper.kconserv[kshift]
        for ka in range(self.nkpts):
            kk = partners[:, ka]
            hole_pairs = e_occ[:, None, :, None] + e_occ[kk, None, None, :]
            np.subtract(e_vir[ka, None, :, None, None], hole_pairs,
                        out=doubles[ka], dtype=energy_dtype)
        nmo = e_occ.shape[1] + e_vir.shape[1]
        if self.frozen is not None or any(
                coeff.shape[1] != nmo for coeff in self.mo_coeff):
            self._mask_frozen(singles, doubles, kshift, const=LARGE_DENOM,
                              inplace=True)
        return diagonal

    @property
    def singles_shape(self):
        """Shape of the singles block before C-order packing."""
        return (self.nocc,)

    @property
    def doubles_shape(self):
        """Shape of the doubles block before C-order packing."""
        return (self.nkpts, self.nkpts, self.nvir, self.nocc, self.nocc)

    def _worker_eri_blocks(self):
        """Keep the hole ladder and higher-order IP coupling blocks."""
        blocks = {'ovoo'}
        if self.method in ('adc(2)-x', 'adc(3)'):
            blocks.update(('oooo', 'oovv', 'ovvo'))
        if self.method == 'adc(3)':
            blocks.update(('ovvv', 'Lov', 'Lvv'))
        return blocks

    @property
    def _worker_workspace_bytes(self):
        """Budget temporary ERI batches for one IP worker, in bytes."""
        return self._result_dtype.itemsize * self.nkpts**2 * self.nmo**4


class KRADCEA(KRADCBase):
    """Electron attachment ADC in the restricted 1p and 2p1h basis."""

    # Shared by IP and EA. The sign fixes the charged energy convention.
    _charged_sign = 1
    _strength_label = 'Spec factor'

    gen_matvec = kadc_rhf_lib.charged_matrix_action
    matvec = kadc_rhf_lib.charged_matvec
    _mask_frozen = kadc_rhf_lib.mask_charged_padding
    _project_guess = kadc_rhf_lib.project_charged_guess
    _metric_overlap = kadc_rhf_lib.charged_metric_overlap

    make_rdm1 = kadc_rhf_properties.make_rdm1
    make_rdm1_eigenvectors = kadc_rhf_properties.make_rdm1_eigenvectors
    get_properties = kadc_rhf_properties.charged_properties
    get_trans_moments = kadc_rhf_properties.charged_transition_moments
    _transition_axes = kadc_rhf_properties.charged_transition_axes
    _root_columns = kadc_rhf_properties.charged_root_columns

    _extended_virtual_ladder = True

    # EA-specific matrix and transition terms.
    _add_second_order_singles = kadc_rhf_terms.add_ea_singles_second_order
    _add_third_order_singles = kadc_rhf_terms.add_ea_singles_third_order
    _apply_adc2_terms = staticmethod(kadc_rhf_terms.apply_ea_adc2_terms)
    _apply_doubles_interaction = staticmethod(
        kadc_rhf_terms.apply_ea_doubles_interaction)
    _apply_third_order_coupling = staticmethod(
        kadc_rhf_terms.apply_ea_third_order_coupling)
    _streamed_matrix_terms = staticmethod(
        kadc_rhf_terms.apply_ea_streamed_terms)
    get_trans_moments_orbital = kadc_rhf_terms.ea_transition_orbital
    _add_state_density = kadc_rhf_properties.add_ea_density

    def get_imds(self, eris=None, kshift=0):
        """Build the 1p block for every k point."""
        if eris is None:
            eris = self.ao2mo()
        singles = np.zeros((self.nkpts, self.nvir, self.nvir),
                           dtype=self.padded_coeff.dtype)
        diagonal = np.arange(self.nvir)
        singles[:, diagonal, diagonal] = self.e_vir
        self._add_second_order_singles(eris, singles)
        if self.method == 'adc(3)':
            self._add_third_order_singles(eris, singles)
        return singles

    def get_shared_imds(self, eris):
        """Build the EA singles blocks once for the requested sectors."""
        return self.get_imds(eris)

    def get_diag(self, kshift, imds=None, eris=None):
        """Build the EA Davidson preconditioner in the 1p, 2p1h basis."""
        if imds is None:
            imds = self.get_imds(eris=eris)
        e_vir, e_occ = self.e_vir, self.e_occ
        dtype = np.result_type(imds, e_vir, e_occ)
        n_singles, n_doubles = self.n_singles, self.n_doubles
        diagonal = np.empty(n_singles + n_doubles, dtype=dtype)
        energy_dtype = np.result_type(e_vir, e_occ, diagonal.real.dtype)
        singles = diagonal[:n_singles]
        doubles = diagonal[n_singles:].reshape(self.doubles_shape)
        singles[:] = np.diagonal(imds[kshift])
        # At each hole momentum, pair every particle with its partner.
        partners = self.khelper.kconserv[kshift]
        for ki in range(self.nkpts):
            kd = partners[:, ki]
            particle_pairs = (
                e_vir[:, None, :, None] + e_vir[kd, None, None, :])
            np.subtract(particle_pairs, e_occ[ki, None, :, None, None],
                        out=doubles[ki], dtype=energy_dtype)
        nmo = e_occ.shape[1] + e_vir.shape[1]
        if self.frozen is not None or any(
                coeff.shape[1] != nmo for coeff in self.mo_coeff):
            self._mask_frozen(singles, doubles, kshift, const=LARGE_DENOM,
                              inplace=True)
        return diagonal

    @property
    def singles_shape(self):
        """Shape of the singles block before C-order packing."""
        return (self.nvir,)

    @property
    def doubles_shape(self):
        """Shape of the doubles block before C-order packing."""
        return (self.nkpts, self.nkpts, self.nocc, self.nvir, self.nvir)

    def _worker_eri_blocks(self):
        """Keep the particle coupling and higher-order EA ladder blocks."""
        blocks = {'ovvv', 'Lov', 'Lvv'}
        if self.method in ('adc(2)-x', 'adc(3)'):
            blocks.update(('ovoo', 'ovvo', 'oovv', 'vvvv'))
        return blocks

    @property
    def _worker_workspace_bytes(self):
        """Budget temporary ERI batches for one EA worker, in bytes."""
        return self._result_dtype.itemsize * self.nkpts**2 * self.nmo**4


class KRADCEE(KRADCBase):
    """Neutral singlet ADC in the 1h1p and 2h2p basis.

    kshift labels hole-minus-particle momentum. Set
    oscillator_strength_mode to supercell or periodic.
    """

    _strength_label = 'Osc strength'

    _extended_virtual_ladder = True
    _worker_options = ('density_gv', 'oscillator_strength_mode')
    _keys = KRADCBase._keys | set(_worker_options) | {'T'}
    oscillator_strength_mode = 'supercell'

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None,
                 mo_energy=None, kpts=None):
        """Initialize the reference and clear cached results."""
        super().__init__(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
        self.density_gv = np.zeros(3)
        if isinstance(mf, KRADCEE):
            self.density_gv = np.array(mf.density_gv, copy=True)
            self.oscillator_strength_mode = mf.oscillator_strength_mode
        self.T = None
        self._reset_momentum_cache()

    def kernel(self, nroots=None, guess=None, eris=None, kptlist=None):
        """Run EE-ADC and expose the flattened transition densities as T."""
        result = super().kernel(nroots, guess=guess, eris=eris, kptlist=kptlist)
        self.T = None
        self._transition_cache = {}
        if self.X is not None and self.compute_properties:
            self._transition_cache = dict(zip(self._kptlist, self.X))
            self.T = self.X.reshape(*self.E.shape, -1)
        return result

    # Singles matrix

    def get_imds(self, eris=None, kshift=0, *, corrections=None):
        """Build the particle–hole singles intermediate for one transfer."""
        if eris is None:
            eris = self.ao2mo()
        # Zeroth and first order: orbital energies, direct and exchange.
        e_occ, e_vir = self.e_occ, self.e_vir
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        singles_block = np.zeros(
            self._singles_ham_shape, dtype=self.padded_coeff.dtype)
        for ki in range(self.nkpts):
            kd = ka_by_ki[ki]
            # A repeated-index view updates only the i-a diagonal, without
            # constructing identities or full four-index energy tensors.
            diagonal = np.einsum('idid->id', singles_block[ki, ki])
            diagonal += e_vir[kd][None, :] - e_occ[ki][:, None]
        for ki, kl in product(range(self.nkpts), repeat=2):
            kd, ka = ka_by_ki[ki], ka_by_ki[kl]
            singles_block[ki, kl] += (
                2 * eris.ovvo[kl, ka, kd].transpose(3, 2, 0, 1))
            singles_block[ki, kl] -= (
                eris.oovv[ki, kl, ka].conj().transpose(0, 3, 1, 2))
        # Higher orders add their corrections to the same tensor.
        self._add_second_order_singles(
            eris, kshift, M=singles_block, corrections=corrections)
        if self.method == 'adc(3)':
            self._add_third_order_singles(eris, kshift, M=singles_block)
        singles_matrix = singles_block.transpose(0, 2, 3, 1, 4, 5).reshape(
            self.n_singles, self.n_singles)
        return singles_matrix

    _add_second_order_singles = kadc_rhf_terms.add_ee_singles_second_order
    _add_third_order_singles = kadc_rhf_terms.add_ee_singles_third_order

    # Matrix action and diagonal for Davidson

    def get_diag(self, kshift=0, imds=None, eris=None):
        """Build the EE Davidson diagonal from singles and doubles energies."""
        singles_block = self.get_imds(eris, kshift) if imds is None else imds
        dtype = np.result_type(self.t2[0], singles_block)
        diagonal = np.empty(self.vector_size(), dtype=dtype)
        diagonal[:self.n_singles] = np.diagonal(singles_block).real
        self._doubles_diagonal(
            kshift, out=diagonal[self.n_singles:].reshape(self.doubles_shape))
        return diagonal

    def gen_matvec(self, kshift, imds=None, eris=None):
        """Prepare the EE matrix action and preconditioner for one transfer."""
        if eris is None:
            eris = self.ao2mo()
        if isinstance(imds, tuple):
            imds = self.get_imds(eris=eris, kshift=kshift, corrections=imds)
        elif imds is None:
            imds = self.get_imds(eris=eris, kshift=kshift)
        diag = self.get_diag(kshift, imds, eris)
        return self.matvec(kshift, imds, eris, diagonal=diag), diag

    def matvec(self, kshift, imds=None, eris=None, *, diagonal=None):
        """Bind the EE matrix action to one momentum transfer."""
        if eris is None:
            eris = self.ao2mo()
        if diagonal is None:
            doubles_diagonal = self._doubles_diagonal(kshift)
        else:
            doubles_diagonal = diagonal[self.n_singles:].real.reshape(
                self.doubles_shape)

        singles_block = self.get_imds(eris, kshift) if imds is None else imds
        context = kadc_rhf_terms.EEContractions(self, eris, kshift)
        maps = self._momentum_maps(kshift)
        chunk_size = kadc_rhf_terms.ee_coupling_batch_size(self)
        if chunk_size > 0:
            add_couplings = kadc_rhf_terms.prepare_batched_ee_coupling(
                context, maps, chunk_size)
        else:
            add_couplings = kadc_rhf_terms.prepare_streamed_ee_coupling(
                eris, context, maps)

        def apply_hamiltonian(trial):
            """Apply the EE Hamiltonian to a packed trial vector."""
            started = logger.process_clock(), logger.perf_counter()
            log = logger.new_logger(self)

            sigma, r1, r2, s1, s2 = kadc_rhf_lib.start_sigma(
                singles_block, trial, self.singles_shape, self.doubles_shape,
                np.result_type(self.t2[0], singles_block, trial))
            np.multiply(doubles_diagonal, r2, out=s2)
            add_couplings(s1, s2, r1, r2)

            # Accumulate each order into the same two response blocks.
            if self.method in ('adc(2)-x', 'adc(3)'):
                context.data.update(r1=r1, r2=r2)
                tables = [kadc_rhf_terms.EE_SIGMA_2X]
                if self.method == 'adc(3)':
                    tables.append(kadc_rhf_terms.EE_SIGMA_3)
                for table in tables:
                    kadc_rhf_terms.accumulate_ee_terms(
                        context, table.get('s1', ()), s1)
                    kadc_rhf_terms.accumulate_ee_terms(
                        context, table.get('s2', ()), s2,
                        signs=(1, 1, -1, -1))

            log.timer_debug1('completed sigma vector calculation', *started)
            return sigma

        return apply_hamiltonian

    # Properties from the converged roots

    def get_properties(self, kshift, U, nroots=None, *, energies=None):
        """Evaluate EE oscillator strengths and transition densities."""
        if nroots is None:
            nroots = self.nroots
        if U.shape != (self.vector_size(), nroots):
            raise ValueError('U must have shape (vector_size(), nroots).')
        # Use saved energies only for the corresponding saved eigenvectors.
        if energies is None:
            if self.E is None or kshift not in self._kptlist:
                raise ValueError('Supply excitation energies for these roots.')
            sector = self._kptlist.index(kshift)
            if not np.array_equal(U.T, self.U[sector, :nroots]):
                raise ValueError('Supply energies matching the given vectors.')
            energies = self.E[sector, :nroots]
        energies = np.asarray(energies)
        if (energies.shape != (nroots,) or not np.isrealobj(energies)
                or not np.all(np.isfinite(energies)) or np.any(energies <= 0)):
            raise ValueError('Supply one positive excitation energy per root.')

        X = self.get_trans_moments(kshift, U).reshape(
            self._transition_shape(nroots))
        if self.oscillator_strength_mode == 'supercell':
            # Fold AO position integrals into the selected Bloch pairs.
            from pyscf.pbc.tools import k2gamma

            mesh = k2gamma.kpts_to_kmesh(self.cell, self.kpts,
                                         bound_by_supmol=False)
            if np.prod(mesh) != self.nkpts:
                raise ValueError(
                    'Supercell strengths require a full commensurate k mesh. '
                    'Use periodic mode for other meshes.')
            scell, phase = k2gamma.get_phase(self.cell, self.kpts, mesh)
            ka_by_ki, _, _ = self._momentum_maps(kshift)
            nao = self.cell.nao_nr()
            nbas = self.cell.nbas
            dipoles = np.zeros((self.nkpts, 3, nao, nao), dtype=complex)

            # Read one bra cell at a time. The two Bloch phases each include
            # 1/sqrt(Nk), giving the matrix element between supercell orbitals.
            for r in range(self.nkpts):
                shells = (r * nbas, (r + 1) * nbas, 0, scell.nbas)
                row = scell.intor('int1e_r', comp=3, shls_slice=shells)
                row = row.reshape(3, nao, self.nkpts, nao)
                weights = phase[r].conj() * phase[:, ka_by_ki]
                dipoles -= einsum('sk,xasb->kxab', weights, row)
            coeff = self.padded_coeff
            dipoles = einsum('kap,kxab,kbq->kxpq', coeff.conj(), dipoles,
                            coeff[ka_by_ki])
            moments = einsum('kxpq,nkpq->nx', dipoles, X)
            return (4.0 / 3.0) * energies * (abs(moments)**2).sum(1), X
        if self.oscillator_strength_mode != 'periodic':
            raise ValueError("oscillator_strength_mode must be 'supercell' "
                             "or 'periodic'.")

        # The spin-free singlet transition amplitude carries sqrt(2/Nk).
        transfer = self.density_gv - self.kpts[kshift]
        q2 = np.dot(transfer, transfer)
        if q2 > 1e-24:
            rho = einsum('kpq,nkpq->n', self.get_density_operator(kshift), X)
            return (4 * energies / (self.nkpts * q2)) * abs(rho)**2, X

        # At zero transfer use the active Bloch velocity operator.
        from pyscf.pbc.gto.pseudo.ppnl_velgauge import (
            get_gth_pp_nl_velgauge_commutator)

        if len(self.cell._ecpbas):
            raise NotImplementedError(
                'Optical strengths require the velocity commutator for ECPs.')
        # int1e_ipovlp supplies p/i. Include the nonlocal GTH current, as
        # in periodic TD-SCF, before transforming to the padded orbital basis.
        ao = np.asarray(self.cell.pbc_intor('int1e_ipovlp', comp=3,
                                            hermi=0, kpts=self.kpts))
        if self.cell.pseudo:
            ao = ao - get_gth_pp_nl_velgauge_commutator(
                self.cell, np.zeros(3), kpts=self.kpts)
        coeff = self.padded_coeff
        velocity = 1j * einsum('kap,kxab,kbq->kxpq', coeff.conj(), ao, coeff)
        moments = einsum('kxpq,nkpq->nx', velocity, X)
        speed2 = (abs(moments)**2).sum(axis=1)
        return 4 * speed2 / (3 * self.nkpts * energies), X

    def get_trans_moments(self, kshift, U=None):
        """Build or retrieve the flattened EE transition densities."""
        if U is None:
            if self.U is None or kshift not in self._transition_cache:
                raise ValueError('Supply eigenvectors or run kernel first.')
            densities = self._transition_cache[kshift]
            return densities.reshape(len(densities), -1)
        U = self.renormalize_eigenvectors(kshift, U, U.shape[1])
        # Select the transition-density contractions for this ADC order.
        context = kadc_rhf_terms.EEContractions(self, kshift=kshift)
        tables = [kadc_rhf_terms.EE_TRANSITION_2]
        if self.method in ('adc(2)-x', 'adc(3)'):
            tables.append(kadc_rhf_terms.EE_TRANSITION_2X)
        if self.method == 'adc(3)':
            tables.append(kadc_rhf_terms.EE_TRANSITION_3)
        densities = np.zeros(
            (U.shape[1], self.nkpts, self.nmo, self.nmo),
            dtype=np.result_type(U, self.t2[0]))
        orbital_slices = {
            'occ': slice(None, self.nocc), 'vir': slice(self.nocc, None),
        }
        # Insert one root into the contraction context and fill its MO density.
        for root in range(U.shape[1]):
            context.data.update(
                r1=U[:self.n_singles, root].reshape(self.singles_shape),
                r2=U[self.n_singles:, root].reshape(self.doubles_shape))
            for table in tables:
                for (row_space, col_space), terms in table.items():
                    rows = orbital_slices[row_space]
                    cols = orbital_slices[col_space]
                    kadc_rhf_terms.accumulate_ee_terms(
                        context, terms, densities[root, :, rows, cols])
        self._transition_cache[kshift] = densities
        return densities.reshape(U.shape[1], -1)

    # Function like 1-RDM.
    def get_density_operator(self, kshift):
        """Build the periodic density operator for this transfer."""
        from pyscf.pbc.df import ft_ao
        coeff = self.padded_coeff
        ka_by_ki, _, _ = self._momentum_maps(kshift)
        q = -self.kpts[kshift]
        operator = np.empty(
            (self.nkpts, self.nmo, self.nmo), dtype=np.complex128)
        # Transform each momentum-matched AO pair density to the MO basis.
        for ki, ka in enumerate(ka_by_ki):
            ao = ft_ao.ft_aopair(
                self.cell,
                np.asarray(self.density_gv).reshape(1, 3),
                kpti_kptj=np.array([self.kpts[ki], self.kpts[ka]]),
                q=q)[0]
            operator[ki] = coeff[ki].conj().T @ ao @ coeff[ka]
        return operator

    # Momentum, worker setup and result storage

    def _reset_momentum_cache(self):
        """Discard transfer maps and transition densities from the last run."""
        self._ee_momentum = {}
        self._transition_cache = {}

    @property
    def _needs_t2_2(self):
        """Full EE transition densities need doubles even at ADC(2)."""
        return not self.approx_trans_moments or super()._needs_t2_2

    def _worker_eri_blocks(self):
        """Keep blocks for transfer-dependent singles and doubles actions."""
        blocks = {'ovoo', 'ovvv', 'Lov', 'Lvv', 'ovvo', 'oovv', 'ovov'}
        if self.method in ('adc(2)-x', 'adc(3)'):
            blocks.update(('oooo', 'vvvv'))
        return blocks

    @property
    def _worker_workspace_bytes(self):
        """Budget singles matrices, couplings and plans for one EE worker."""
        coupling_bytes = min(
            kadc_rhf_terms.ee_coupling_workspace_bytes(self), 256_000_000)
        itemsize = self._result_dtype.itemsize
        return 3 * itemsize * self.n_singles**2 + coupling_bytes + 128_000_000

    def _prepare_worker_arrays(self, arrays):
        """Share small DF ovvv tensors across EE workers, once per solve."""
        if 'ovvv' in arrays or 'Lov' not in arrays:
            return
        nocc, nvir, nkpts = self.nocc, self.nvir, self.nkpts
        shape = (nkpts, nkpts, nkpts, nocc, nvir, nvir, nvir)
        dtype = arrays['Lov'].dtype
        size = np.prod(shape) * dtype.itemsize
        available = (self.max_memory - lib.current_memory()[0]) * 1e6
        scratch = shutil.disk_usage(lib.param.TMPDIR).free
        if size > min(128e6, available * 0.05, scratch * 0.1):
            return
        blocks = np.empty(shape, dtype=dtype)
        for ki, ka, kb in np.ndindex(shape[:3]):
            kc = self.khelper.kconserv[ki, ka, kb]
            blocks[ki, ka, kb] = _ChemistsERIs.ovvv_df(
                arrays['Lov'][ki, ka], arrays['Lvv'][kb, kc]) / nkpts
        arrays['ovvv'] = blocks
        del arrays['Lov']
        if self.method == 'adc(2)':
            del arrays['Lvv']

    def _can_batch_ee_singles(self):
        """Check whether the EE second-order singles workspace fits in RAM.

        The estimate allows for copies of the doubles amplitudes, integral
        blocks and contraction temporaries. Recheck the live memory budget
        before each use because max_memory and process usage can change.
        """
        available = (self.max_memory - lib.current_memory()[0]) * 1e6
        return 6 * self.t2[0].nbytes < available

    def get_shared_imds(self, eris):
        """Build transfer-independent EE one-body corrections when they fit."""
        if self._can_batch_ee_singles():
            return kadc_rhf_terms.ee_singles_one_body_corrections(
                np.asarray(self.t2[0]), np.asarray(eris.ovov),
                self.khelper.kconserv)

    @property
    def _transition_axes(self):
        """Return the root, momentum and MO axes of each EE density array."""
        return (None, self.nkpts, self.nmo, self.nmo)

    def _root_columns(self, kshift, roots):
        """Store singlet-normalized roots and return them as columns."""
        # EE stores metric-normalized roots even with properties disabled.
        return super().renormalize_eigenvectors(kshift, roots.T, len(roots))

    def _metric_overlap(self, kshift, left, right):
        """Evaluate the neutral singlet metric with both hole axes swapped."""
        split = self.n_singles
        bra = left[split:].reshape(self.doubles_shape)
        ket = right[split:].reshape(self.doubles_shape)
        exchanged = ket.swapaxes(0, 1).swapaxes(3, 4)
        return np.vdot(left, right) - 0.5 * np.vdot(bra, exchanged)

    def renormalize_eigenvectors(self, kshift, U, nroots=None):
        """Return a singlet-metric-normalized copy of the root columns."""
        return super().renormalize_eigenvectors(kshift, U, nroots, copy=True)

    def _momentum_maps(self, kshift):
        """Return the EE particle, inverse hole and doubles k maps.

        All momenta are conserved modulo a reciprocal lattice vector.
        """
        if kshift not in self._ee_momentum:
            ka_by_ki = self.khelper.kconserv[:, kshift, 0].copy()
            ki_by_ka = np.empty_like(ka_by_ki)
            ki_by_ka[ka_by_ki] = np.arange(self.nkpts)
            lattice = self.cell.lattice_vectors() / (2 * np.pi)
            kpts = self.kpts
            # Match the fourth momentum modulo a reciprocal lattice vector.
            momenta = (kpts[:, None, None, :] - kpts[:, None, :]
                       + kpts - kpts[kshift])
            doubles = np.full((self.nkpts,) * 3, -1, dtype=int)
            for index, kpt in enumerate(kpts):
                scaled = einsum('wx,klmx->wklm', lattice, momenta - kpt)
                mask = np.sum(abs(scaled - np.rint(scaled)), axis=0) < 1e-9
                doubles[mask] = index
            if np.any(doubles < 0):
                raise ValueError('K-point mesh is not closed under momentum '
                                 'conservation for this excitation shift.')
            self._ee_momentum[kshift] = ka_by_ki, ki_by_ka, doubles
        return self._ee_momentum[kshift]

    def _doubles_diagonal(self, kshift, out=None):
        """Fill the zeroth-order EE doubles energies."""
        e_occ, e_vir = self.e_occ, self.e_vir
        _, _, kconserv = self._momentum_maps(kshift)
        if out is None:
            dtype = np.result_type(e_occ, e_vir)
            out = np.empty(self.doubles_shape, dtype=dtype)
        # Fix one hole momentum to bound the temporary virtual-pair array.
        for ki in range(self.nkpts):
            occupied = e_occ[ki, :, None] + e_occ[:, None, :]
            virtual = (e_vir[None, :, :, None]
                       + e_vir[kconserv[ki].T][:, :, None, :])
            np.subtract(virtual[:, :, None, None, :, :],
                        occupied[:, None, :, :, None, None], out=out[ki])
        return out


    @property
    def singles_shape(self):
        """Shape of the singles block before C-order packing."""
        return (self.nkpts, self.nocc, self.nvir)

    @property
    def doubles_shape(self):
        """Shape of the doubles block before C-order packing."""
        return (self.nkpts,) * 3 + (self.nocc,) * 2 + (self.nvir,) * 2

    @property
    def _singles_ham_shape(self):
        """Unflattened particle–hole matrix shape."""
        return (self.nkpts, self.nkpts, self.nocc, self.nvir,
                self.nocc, self.nvir)
