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
# Author: Ning-Yuan Chen <cny003@outlook.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

r"""Frozen-natural-orbital spaces and additive corrections for periodic ADC.

Diagonalize a correlated virtual one-particle density at each k point,
select the leading natural orbitals, then diagonalize the projected Fock
matrix in the retained space. The driver supports ground-state and charged
state-specific/state-averaged densities, together with multiple independent
truncation settings. Numerical examples include their imports and build
their own two-k-point helium reference ``kmf``.
"""

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.adc.kadc_base import KRADCBase, mo_splitter
from pyscf.pbc.adc.kadc_rhf_ip import KRADCIP
from pyscf.pbc.adc.kadc_rhf_ea import KRADCEA
from pyscf.pbc.adc.kadc_rhf_ee import KRADCEE
from pyscf.pbc.mp.kmp2 import padding_k_idx


def _count_thresholds(thresh, pct_occ, nvir_act):
    r"""Determine how many independent FNO truncation runs were requested.

    Args:
        thresh: Occupation cutoff, scalar, sequence or None.
        pct_occ: Cumulative-occupation fraction, scalar, sequence or None.
        nvir_act: Retained virtual count, scalar, sequence or None.

    Returns:
        int: Maximum sequence length, with a minimum of one. Scalars are
        reused by _pick() for every run. Sequence lengths are not validated
        here; callers should supply equally long sequences for all varying
        parameters so later indexed selections are defined.

    Examples:
        >>> from pyscf.pbc.adc.kadc_fno import _count_thresholds
        >>> _count_thresholds([0.0001, 1e-05], None, None)
        2
        >>> _count_thresholds(0.0001, None, 3)
        1
    """
    n = 1
    for val in (thresh, pct_occ, nvir_act):
        if val is not None and isinstance(val, (list, tuple, np.ndarray)):
            n = max(n, len(val))
    return n


def _pick(param, i):
    r"""Select a per-run FNO parameter while broadcasting scalar settings.

    Args:
        param: Scalar, list, tuple, NumPy array or None.
        i (int): Zero-based run index; used only for sequence parameters.

    Returns:
        object: param[i] for a sequence, otherwise param itself. None remains
        None. Ordinary indexing errors propagate if a sequence is too short.

    Examples:
        >>> from pyscf.pbc.adc.kadc_fno import _pick
        >>> _pick([0.2, 0.4], 1), _pick(0.2, 1), _pick(None, 0) is None
        (0.4, 0.2, True)
    """
    if param is not None and isinstance(param, (list, tuple, np.ndarray)):
        return param[i]
    return param


def _selected_states(ref_state, kptlist):
    """Return one list of zero-based roots per selected charged sector.

    A flat root list applies to every requested sector. Nested lists specify
    a different set of roots for each sector, in the supplied sector order.
    """
    def valid_indices(values):
        return (isinstance(values, list) and len(values) > 0
                and all(isinstance(i, (int, np.integer)) and i >= 0
                        for i in values))

    if not isinstance(ref_state, (tuple, list)) or len(ref_state) != 2:
        raise ValueError('Use ref_state=(roots, sectors) with zero-based '
                         'lists, or None for the ground state.')
    roots, sectors = ref_state
    if not valid_indices(sectors) or any(k not in kptlist for k in sectors):
        raise ValueError('Select a nonempty list of sectors from kptlist.')
    if valid_indices(roots):
        roots = [roots] * len(sectors)
    if (not isinstance(roots, list) or len(roots) != len(sectors)
            or not all(valid_indices(group) for group in roots)):
        raise ValueError('Supply a nonempty list of zero-based roots '
                         'or one such list per sector.')
    return list(roots), sectors


class _KRADCFNO(KRADCBase):
    r"""Generate periodic frozen natural orbitals and additive ADC corrections.

    The natural orbitals diagonalize the virtual block of a correlated density,
    :math:`D_{vv}(k)V(k)=V(k)n(k)`. The retained subspace is semicanonicalized
    by diagonalizing :math:`V_{keep}^\dagger F_{vv}V_{keep}`. Occupied orbitals
    and previously frozen spaces are retained in the resulting MO ordering.

    Args:
        mf (KRHF, Cell or KRADCBase): Restricted periodic reference or ADC
            object.
        frozen (int or sequence, optional): Initial KMP2 frozen-space setting.
        mo_coeff, mo_occ, mo_energy (sequence[ndarray], optional): Per-k
            orbital overrides as in KRADCBase.
        kpts (array_like, optional): Mesh for Cell inputs, default Gamma.

    Attributes:
        mode (str): 'min' keeps a common virtual count equal to the largest
            per-k requested count; 'per_kpt' keeps each count independently. At
            least one active virtual is retained at every k point.
        ref_state: None selects the ground density. For IP or EA use
            (roots, sectors) with zero-based lists. For example, ([0], [1])
            selects the first root in sector 1. Supply one root list per
            sector to average different roots at different momenta.
        rdm1_ss (ndarray): Ground/state-averaged density defining the FNOs.
        e_can, v_can, p_can: Canonical energies, vectors and strengths.
        e_corr_can (float): Canonical reference correlation energy per cell.
        e_ssfno, v_ssfno, p_ssfno: Corresponding results in FNO spaces.
        e_corr_fno: Active-space correlation energy, scalar or per-run list.
        delta_e, delta_e_corr: Canonical-minus-FNO excitation/correlation
            corrections, in Hartree. Use correct()/correct_corr() to add them.

    nvir_act takes precedence over pct_occ, which takes precedence over thresh.
    Sequence-valued settings request independent truncations from one canonical
    density; result/orbital attributes become per-run lists. Amplitude scratch
    arrays correspond to the final run, rather than a list of all runs.

    Methods:
        ground_state_energy: Generate FNO spaces and compute their reference
            correlation energies.
        kernel: Generate ground/state-specific FNO spaces and charged
            excitation corrections.
        compute_correction: Calculate canonical-minus-FNO corrections with the
            current ADC method.
        correct: Add a stored canonical-minus-FNO correction to excitation
            energies.
        correct_corr: Add a stored canonical-minus-FNO reference correlation
            correction.
        make_ss_rdm1: Compute the canonical reference and the density used to
            define FNOs.
        make_fno: Rotate virtual MOs to retained semicanonical natural-orbital
            subspaces.

    Examples:
        Create the two-k-point helium reference below; lattice vectors
        are in Angstrom and energies are in Hartree:

        >>> import numpy as np
        >>> from pyscf.pbc import gto, scf
        >>> from pyscf.pbc.adc import KRADCIPFNO
        >>> cell = gto.M(
        ...     atom='He 0 0 0',
        ...     a=np.eye(3) * 3,
        ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
        ...     verbose=0)
        >>> kmf = scf.KRHF(
        ...     cell, cell.make_kpts([1, 1, 2]),
        ...     exxdiv=None).density_fit().run()
        >>> mykradc_fno = KRADCIPFNO(kmf)
        >>> energy = mykradc_fno.ground_state_energy(nvir_act=1)
        >>> round(energy, 8), round(mykradc_fno.correct_corr(energy), 8)
        (-0.00416766, -0.00416766)
        >>> int(mykradc_fno.nvir), len(mykradc_fno.mo_coeff)
        (1, 2)
    """
    _excitation_fields = ('delta_e', 'e_ssfno', 'v_ssfno', 'p_ssfno')
    _keys = KRADCBase._keys | set(_excitation_fields) | {
        'e_can', 'v_can', 'e_corr_can', 'rdm1_ss', 'mode', 'ref_state',
        'delta_e_corr', 'p_can', 'e_corr_fno',
    }

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None,
                 mo_energy=None, kpts=None):
        r"""Initialize the reference driver and unset FNO/correction results.

        Args:
            mf (KRHF, Cell or KRADCBase): Reference for the concrete FNO
                sector.
            frozen (int or sequence, optional): Initial frozen-space
                specification, None inherits an ADC source setting or freezes
                no orbitals.
            mo_coeff, mo_occ, mo_energy (sequence[ndarray], optional): Orbital
                replacements passed to the KRADCBase reference initializer.
            kpts (array_like, optional): Mesh for Cell inputs, default Gamma.

        Returns:
            None: Choose common-count mode and ground-density FNOs. No ADC
            calculation or natural orbital transformation is performed during
            construction.
        """
        super().__init__(mf, frozen, mo_coeff, mo_occ, mo_energy, kpts)
        # Keep canonical results alongside each truncation correction.
        self.delta_e = None
        self.delta_e_corr = None
        self.e_can = None
        self.v_can = None
        self.p_can = None
        self.e_corr_can = None
        self.rdm1_ss = None
        self.mode = "min"
        self.ref_state = None
        self.e_corr_fno = None

    def _reset_adc_state(self):
        r"""Clear reference/solver caches before recalculating in a changed FNO
        space.

        Returns:
            None: Drop t1, t2 and the virtual-ladder intermediate. Clear
            cached orbital padding and any automatic chunk estimate. Canonical
            energies, FNO densities and correction results remain available.
            The next amplitude calculation replaces the previous scratch owner.
        """
        self.t1 = None
        self.t2 = None
        self._invalidate_orbitals()
        self.imds.t2_1_vvvv = None

    def ground_state_energy(self, *, thresh=1e-4,
                            pct_occ=None, nvir_act=None):
        r"""Generate FNO spaces and compute their reference correlation
        energies.

        Compute one canonical reference density, then construct each requested
        truncation from the same canonical MOs. Record the per-cell additive
        correction :math:`\Delta E_c=E_c^{can}-E_c^{FNO}` separately from the
        returned active-space energy. This method selects ground-density FNOs,
        setting ref_state to None.

        Args:
            thresh (float or sequence): Natural occupation cutoff, default
                1e-4;
                retain occupations strictly greater than this cutoff when no
                higher-priority selection is given.
            pct_occ (float or sequence, optional): Fraction in [0,1] used by
                the
                cumulative-occupation rule documented in make_fno().
            nvir_act (int or sequence, optional): Explicit virtual count,
                taking
                precedence over both pct_occ and thresh.

        Returns:
            float or list[float]: Active-space correlation energy in Hartree
            per
            primitive cell for each run. Store it as e_corr_fno; delta_e_corr
            is
            separate. With multiple runs, MO coefficients, energies,
            occupations
            and frozen lists become per-run collections. Amplitudes remain
            those
            of the last run. correct_corr() adds the corresponding correction.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIPFNO
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradc_fno = KRADCIPFNO(kmf)
            >>> energies = mykradc_fno.ground_state_energy(nvir_act=[1, 1])
            >>> np.round(energies, 8).tolist()
            [-0.00416766, -0.00416766]
            >>> len(mykradc_fno.mo_coeff), len(mykradc_fno.delta_e_corr)
            (2, 2)
        """
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)
        logger.info(self, 'generate fno with correction for the ground state')
        self.ref_state = None

        # Build the reference density once for the entire threshold scan.
        self.make_ss_rdm1(log, cput0, if_gs=True)

        self._scan_thresholds(thresh, pct_occ, nvir_act, if_gs=True)
        log.timer('gs FNO', *cput0)
        return self.e_corr_fno

    def kernel(self, nroots=None, guess=None, *, thresh=1e-4,
               pct_occ=None, nvir_act=None, kptlist=None):
        r"""Generate ground/state-specific FNO spaces and excitation
        corrections.

        Compute canonical results, form the reference density selected by
        ref_state, and solve each FNO space at the same ADC order. Store
        :math:`\Delta E_n=E_n^{can}-E_n^{FNO}` for subsequent additive
        correction.
        State-specific/state-averaged densities use the charged IP/EA density
        API.

        Args:
            nroots (int): Canonical/FNO roots per selected sector. Nonpositive
                counts request ground-state FNO energies only and clear old
                roots.
            guess (array_like, optional): Trial vectors must fit both the
                canonical and truncated spaces. Use None to generate new
                guesses after virtual truncation.
            thresh (float or sequence): Natural-occupation cutoff, default
                1e-4.
            pct_occ (float or sequence, optional): Cumulative occupation
                criterion.
            nvir_act (int or sequence, optional): Active virtual count.
                This takes precedence over pct_occ and then thresh.
            kptlist (sequence[int], optional): Momentum sectors, default all k
                points.

        Returns:
            None or float or list[float]: Positive-root runs store results in
            e_ssfno/v_ssfno/p_ssfno, e_corr_fno and correction attributes and
            return
            None. Multiple settings produce per-run lists. Nonpositive-root
            runs
            return the scalar/list from ground_state_energy() instead.

        Raises:
            TypeError: nroots is not an integer.
            ValueError: ref_state is outside the solved roots or has an invalid
                selection format.
            NotImplementedError: EE truncation requires a ground-state
                reference.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIPFNO
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradc_fno = KRADCIPFNO(kmf)
            >>> result = mykradc_fno.kernel(1, nvir_act=1, kptlist=[0])
            >>> result is None, mykradc_fno.e_ssfno.shape
            (True, (1, 1))
            >>> mykradc_fno.correct(mykradc_fno.e_ssfno).round(6).tolist()
            [[0.371589]]
        """
        if nroots is None:
            nroots = self.nroots
        if not isinstance(nroots, (int, np.integer)):
            raise TypeError('nroots must be an integer.')
        # A reference-only calculation needs no state selection.
        if nroots < 1:
            energy = self.ground_state_energy(
                thresh=thresh, pct_occ=pct_occ, nvir_act=nvir_act)
            self._clear_excitations()
            logger.info(self, f'nroots = {nroots}; only the FNO ground state '
                        'was calculated.')
            return energy
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)
        kptlist = list(range(self.nkpts) if kptlist is None else kptlist)

        # Use the same canonical density for every virtual-space cutoff.
        self.make_ss_rdm1(log, cput0, kptlist, nroots, guess)

        self._scan_thresholds(thresh, pct_occ, nvir_act, kptlist=kptlist,
                              nroots=nroots, guess=guess)
        log.timer('es FNO', *cput0)

    def _scan_thresholds(self, thresh, pct_occ, nvir_act, *, if_gs=False,
                         kptlist=None, nroots=None, guess=None):
        """Apply each cutoff independently to the same canonical orbitals.

        Reuse one density for the entire scan. A single run keeps the usual
        attributes. Multiple runs add an outer threshold axis to orbitals,
        energies, and the corrections defined by the sector.
        """
        count = _count_thresholds(thresh, pct_occ, nvir_act)
        canonical = self.mo_coeff, self.mo_energy, self.frozen
        fields = ('mo_coeff', 'mo_energy', 'frozen', 'delta_e_corr',
                  'e_corr_fno')
        if not if_gs:
            fields += self._excitation_fields
        results = {name: [] for name in fields}
        log = logger.new_logger(self)
        for i in range(count):
            start = logger.process_clock(), logger.perf_counter()
            self.mo_coeff, self.mo_energy, self.frozen = canonical
            self.make_fno(self.rdm1_ss, log, thresh=_pick(thresh, i),
                          pct_occ=_pick(pct_occ, i),
                          nvir_act=_pick(nvir_act, i))
            self._reset_adc_state()
            self.compute_correction(kptlist, nroots, guess, if_gs=if_gs)
            self.e_corr_fno = self.e_corr
            if count > 1:
                for name in fields:
                    results[name].append(getattr(self, name))
            log.timer(f'FNO cutoff {i + 1}/{count}', *start)

        if count > 1:
            self.mo_occ = [[np.copy(occ) for occ in self.mo_occ]
                           for _ in range(count)]
            for name, values in results.items():
                setattr(self, name, values)

    def compute_correction(self, kptlist=None, nroots=None, guess=None,
                           if_gs=False):
        r"""Calculate canonical-minus-FNO corrections with the current ADC
        method.

        The canonical energies must already be stored by make_ss_rdm1(). Solve
        the truncated space with the underlying sector driver. Default
        ADC(2) gives MP2/ADC(2) correction data; other method settings use
        their own equations.

        Args:
            kptlist (sequence[int], optional): Use the same sectors in the
                same order as the canonical calculation. Corrections follow
                the requested row order, including subsets of the mesh.
            nroots (int, optional): Roots per sector for excitation runs.
            guess (array_like, optional): Trial vectors in the current FNO
                layout.
            if_gs (bool): Compute only the FNO reference correlation when True.

        Returns:
            None: Update e_corr and delta_e_corr=e_corr_can-e_corr. Excitation
            runs also update e_ssfno/v_ssfno/p_ssfno and delta_e=e_can-e_ssfno,
            with additional corrections supplied by the sector.

        Examples:
            After preparing canonical energies and FNO orbitals, call
            ``solver.compute_correction(if_gs=True)`` for the energy offset.
        """
        if if_gs:
            super().ground_state_energy()
        else:
            self.e_ssfno, self.v_ssfno, self.p_ssfno, _ = super().kernel(
                nroots, guess=guess, kptlist=kptlist)
            self.delta_e = self.e_can - self.e_ssfno
        self.delta_e_corr = self.e_corr_can - self.e_corr

    def correct(self, e, i=None):
        r"""Add a stored canonical-minus-FNO correction to excitation energies.

        Args:
            e (float or ndarray): Excitation energies in Hartree, with shape
                compatible with the stored sector/root correction.
            i (int, optional): Run index for sequence-valued truncation
                settings.
                With None, use delta_e directly, as for a single FNO space.

        Returns:
            float or ndarray: e + delta_e[i], or e + delta_e for a single run.
            The input and stored correction are not modified. Correction data
            must already exist from kernel()/compute_correction().

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIPFNO
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradc_fno = KRADCIPFNO(kmf)
            >>> mykradc_fno.delta_e = np.array([[0.01, 0.02]])
            >>> mykradc_fno.correct(np.array([[1.0, 2.0]])).tolist()
            [[1.01, 2.02]]
        """
        return e + (self.delta_e[i] if i is not None else self.delta_e)

    def correct_corr(self, e, i=None):
        r"""Add a stored canonical-minus-FNO reference correlation correction.

        Args:
            e (float or ndarray): Reference correlation contribution in Hartree
                per primitive cell, rather than the SCF total energy.
            i (int, optional): Truncation-run index when delta_e_corr is a
                list.
                With None, use the scalar single-run correction directly.

        Returns:
            float or ndarray: e plus the selected delta_e_corr. Correction data
            must already exist; neither input nor stored data are modified.

        Examples:
            >>> import numpy as np
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIPFNO
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradc_fno = KRADCIPFNO(kmf)
            >>> energy = mykradc_fno.ground_state_energy(nvir_act=1)
            >>> round(mykradc_fno.correct_corr(energy), 8)
            -0.00416766
        """
        return (e + (self.delta_e_corr[
            i] if i is not None else self.delta_e_corr))

    def make_ss_rdm1(self, log, cput0, kptlist=None, nroots=None, guess=None,
                     if_gs=False):
        r"""Compute the canonical reference and the density used to define
        FNOs.

        Args:
            log (logger.Logger): Logger for memory, selection and timing
                messages.
            cput0 (tuple[float, float]): Initial CPU/wall timer pair.
            kptlist (sequence[int], optional): Canonical sectors when
                if_gs=False; their order determines stored excitation arrays.
            nroots (int, optional): Roots per sector for the canonical
                run.
            guess (array_like, optional): Canonical-layout initial root
                vectors.
            if_gs (bool): Compute only the canonical ground state when True;
                ref_state must then be None.

        Returns:
            None: Store e_corr_can and rdm1_ss, shaped (nkpts, nmo_full,
            nmo_full),
            with frozen MOs restored by the density API. Excitation runs
            additionally
            store e_can/v_can/p_can. Discard canonical amplitudes after
            building the density and keep the results for correction.

        Raises:
            ValueError: The root and sector lists in ref_state have
                inconsistent lengths or invalid element types.

        Examples:
            >>> import numpy as np
            >>> from pyscf.lib import logger
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIPFNO
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradc_fno = KRADCIPFNO(kmf)
            >>> log = logger.Logger(mykradc_fno.stdout, 0)
            >>> started = logger.process_clock(), logger.perf_counter()
            >>> mykradc_fno.make_ss_rdm1(log, started, if_gs=True)
            >>> mykradc_fno.rdm1_ss.shape, mykradc_fno.t2 is None
            ((2, 2, 2), True)
        """
        selection = None
        if self.ref_state is not None:
            if if_gs:
                raise ValueError('Ground-state FNOs require ref_state=None.')
            kptlist = list(range(self.nkpts) if kptlist is None else kptlist)
            selection = self._select_states(kptlist)

        if if_gs:
            super().ground_state_energy()
        else:
            self.e_can, self.v_can, self.p_can, _ = super().kernel(
                nroots, guess=guess, kptlist=kptlist)
        self.e_corr_can = self.e_corr
        if selection is None:
            self.rdm1_ss = self.make_ref_rdm1()
        else:
            self.rdm1_ss = self._selected_density(*selection)
        log.info(f'Current memory use: {lib.current_memory()[0]:.0f} MB')
        log.timer('FNO reference density', *cput0)

        # Discard amplitudes and intermediates tied to the canonical space.
        self.t1 = None
        self.t2 = None
        self.imds.t2_1_vvvv = None

    def make_fno(self, rdm1_ss, log, thresh=None, pct_occ=None,
                 nvir_act=None):
        r"""Rotate virtual MOs to retained semicanonical natural-orbital
        subspaces.

        Diagonalize each correlated virtual density, sort natural occupations
        in
        descending order, select leading vectors and diagonalize the canonical
        Fock matrix projected into the retained space. Frozen occupied and
        virtual
        MOs are retained; discarded natural orbitals become frozen virtuals.

        Args:
            rdm1_ss (ndarray): Density with frozen MOs restored, shape
                (nkpts, nmo_full, nmo_full), matching the current canonical
                orbitals.
            log (logger.Logger): Logger for automatic one-orbital retention
                messages.
            thresh (float, optional): Keep natural occupations strictly above
                this
                value, if neither higher-priority criterion is supplied.
            pct_occ (float, optional): Keep entries whose normalized cumulative
                occupation is <= pct_occ, including np.isclose boundary values.
                This is the implemented prefix rule; it does not add the next
                orbital when that would exceed the requested fraction.
            nvir_act (int, optional): Keep this many leading natural orbitals,
                taking precedence over pct_occ and thresh. At least one
                selection
                criterion must be supplied to this low-level method.

        Returns:
            None: Replace mo_coeff, mo_energy and frozen with one entry per k
            point.
            MO order becomes frozen occupied, active occupied, retained
            virtual,
            discarded virtual, earlier frozen virtual. mode='min' keeps the
            largest
            per-k requested count everywhere; other modes use individual
            counts.
            At least one virtual is retained. The driver clears
            amplitude/orbital
            caches before using the changed space for a new ADC calculation.

        Examples:
            >>> import numpy as np
            >>> from pyscf.lib import logger
            >>> from pyscf.pbc import gto, scf
            >>> from pyscf.pbc.adc import KRADCIPFNO
            >>> cell = gto.M(
            ...     atom='He 0 0 0',
            ...     a=np.eye(3) * 3,
            ...     basis=[[0, (1.0, 1.0)], [0, (0.5, 1.0)]],
            ...     verbose=0)
            >>> kmf = scf.KRHF(
            ...     cell, cell.make_kpts([1, 1, 2]),
            ...     exxdiv=None).density_fit().run()
            >>> mykradc_fno = KRADCIPFNO(kmf)
            >>> log = logger.Logger(mykradc_fno.stdout, 0)
            >>> started = logger.process_clock(), logger.perf_counter()
            >>> mykradc_fno.make_ss_rdm1(log, started, if_gs=True)
            >>> mykradc_fno.make_fno(mykradc_fno.rdm1_ss, log, nvir_act=1)
            >>> len(mykradc_fno.mo_coeff), mykradc_fno.mo_coeff[0].shape
            (2, (2, 2))
        """
        nocc = self.nocc
        no_coeff = []
        no_frozen = []
        no_energy = []
        V_trunc = []
        padding_convention = padding_k_idx(self, kind='joint')

        # Rank virtual natural orbitals by occupation at each k point.
        T = []
        for kpt in range(self.nkpts):
            masks = mo_splitter(self, kpt)
            if self.frozen is None:
                idx_k = padding_convention[kpt]
            else:
                idx_k = np.where(masks[1] | masks[2])[0]
            rdm1_ss_comp = rdm1_ss[kpt][np.ix_(idx_k, idx_k)]
            n, V_k = np.linalg.eigh(rdm1_ss_comp[nocc:, nocc:])
            idx = np.argsort(n)[::-1]
            n, V_k = n[idx], V_k[:, idx]
            V_trunc.append(V_k)
            if nvir_act is not None:
                T.append(np.arange(len(n)) < nvir_act)
            elif pct_occ is not None:
                cumsum = np.cumsum(n / np.sum(n))
                T.append(np.array(
                    [c <= pct_occ or np.isclose(c, pct_occ) for c in cumsum]))
            else:
                T.append(n > thresh)

        # In min mode, use the largest retained count across the k mesh.
        n_keep_union = None
        if self.mode.lower() == "min":
            n_keep_union = max(int(np.sum(t)) for t in T)
            if n_keep_union == 0:
                log.warn(('All virtual orbitals were requested to be frozen.\n'
                    'At least one virtual orbital must be retained for '
                    'ADC calculations.\nKeeping one virtual orbital '
                    'automatically.'))
                n_keep_union = 1

        for kpt in range(self.nkpts):
            masks = mo_splitter(self, kpt)
            V_trunc_k = V_trunc[kpt]
            if n_keep_union is not None:
                n_keep = min(n_keep_union, V_trunc_k.shape[1])
            else:
                n_keep = int(np.sum(T[kpt]))
                if n_keep == 0:
                    log.warn(f'All virtual orbitals frozen at kpt {kpt}; '
                             'keeping one.')
                    n_keep += 1
                    T[kpt][0] = True

            moeoccfrz0, moeocc, moevir, moevirfrz0 = [
                self.mo_energy[kpt][m] for m in masks]
            orboccfrz0, orbocc, orbvir, orbvirfrz0 = [
                self.mo_coeff[kpt][:, m] for m in masks]
            # Semicanonicalize the Fock block for the retained virtuals.
            F_can = np.diag(moevir)
            F_trunc = V_trunc_k.T.conj().dot(F_can).dot(V_trunc_k)
            e_trunc, Z_trunc = np.linalg.eigh(F_trunc[:n_keep, :n_keep])
            e_fro = np.diagonal(F_trunc[n_keep:, n_keep:]).copy()
            U_vir_act = orbvir.dot(V_trunc_k[:, :n_keep]).dot(Z_trunc)
            U_vir_fro = orbvir.dot(V_trunc_k[:, n_keep:])
            # Keep original frozen orbitals at the ends of the new MO ordering.
            no_comp = (orboccfrz0, orbocc, U_vir_act, U_vir_fro, orbvirfrz0)
            no_e_comp = (moeoccfrz0, moeocc, e_trunc, e_fro, moevirfrz0)
            no_coeff_k = np.hstack(no_comp)
            no_energy_k = np.hstack(no_e_comp)
            nocc_loc = np.cumsum([0] + [x.shape[1] for x in no_comp]).astype(
                int)
            no_frozen_k = np.hstack((
                np.arange(nocc_loc[0], nocc_loc[1]),
                np.arange(nocc_loc[3], nocc_loc[5]),
            )).astype(int)
            no_coeff.append(no_coeff_k)
            no_energy.append(no_energy_k)
            no_frozen.append(no_frozen_k)

        self.mo_coeff, self.mo_energy, self.frozen = (
            no_coeff, no_energy, no_frozen)


class _ChargedFNO(_KRADCFNO):
    """IP and EA can select charged densities and match quasiparticle poles.

    With if_ref_qp enabled, each root index counts only poles with strength
    above is_qp in the requested sector. Otherwise it indexes all roots.
    delta_e_qp stores canonical minus truncated energies for matching poles.
    """

    if_ref_qp = True
    is_qp = 0.5
    delta_e_qp = None
    _excitation_fields = _KRADCFNO._excitation_fields + ('delta_e_qp',)
    _keys = _KRADCFNO._keys | {'if_ref_qp', 'is_qp', 'delta_e_qp'}

    def _select_states(self, kptlist):
        """Validate root lists before starting the canonical calculation."""
        return _selected_states(self.ref_state, kptlist)

    def _selected_density(self, roots, sectors):
        """Average the selected charged densities with equal weight."""
        if self.if_ref_qp:
            for i, sector in enumerate(sectors):
                row = self._kptlist.index(sector)
                poles = np.flatnonzero(self.p_can[row] > self.is_qp)
                if max(roots[i]) >= len(poles):
                    raise ValueError(
                        f'Too few quasiparticle roots in sector {sector}.')
                roots[i] = poles[roots[i]].tolist()
        logger.info(self, 'Averaging roots %s in sectors %s', roots, sectors)
        densities = self.make_rdm1(root=roots, K_idx=sectors, if_ss=True)
        average = np.zeros_like(densities[0][0])
        nstates = sum(map(len, roots))
        for group in densities:
            for density in group:
                average += density / nstates
        return average

    def compute_correction(self, kptlist=None, nroots=None, guess=None,
                           if_gs=False):
        """Match quasiparticle energies by rank within each saved row."""
        super().compute_correction(kptlist, nroots, guess, if_gs)
        self.delta_e_qp = None
        if if_gs or not self.if_ref_qp:
            return
        self.delta_e_qp = []
        for row in range(len(self.e_can)):
            canonical = self.e_can[row, self.p_can[row] > self.is_qp]
            truncated = self.e_ssfno[row, self.p_ssfno[row] > self.is_qp]
            count = min(len(canonical), len(truncated))
            self.delta_e_qp.append(canonical[:count] - truncated[:count])


class KRADCIPFNO(_ChargedFNO, KRADCIP):
    r"""IP-ADC with frozen natural orbitals and optional state-specific
    densities.

    Accepts the same reference inputs as KRADCIP. Common FNO settings and
    truncation/correction methods are documented by _KRADCFNO.

    Methods:
        Inherits kernel, ground_state_energy, make_fno and correction methods
            from _KRADCFNO.
    """


class KRADCEAFNO(_ChargedFNO, KRADCEA):
    r"""EA-ADC with frozen natural orbitals and optional state-specific
    densities.

    Accepts the same reference inputs as KRADCEA. Common FNO settings and
    truncation/correction methods are documented by _KRADCFNO.

    Methods:
        Inherits kernel, ground_state_energy, make_fno and correction methods
            from _KRADCFNO.
    """


class KRADCEEFNO(_KRADCFNO, KRADCEE):
    r"""EE-ADC with FNOs generated from the correlated reference density.

    Accepts the same reference inputs as KRADCEE. Set ref_state=None: EE
    transition densities do not supply state-specific FNO densities.

    Methods:
        Inherits kernel, ground_state_energy, make_fno and correction methods
            from _KRADCFNO.
    """

    _keys = _KRADCFNO._keys | KRADCEE._keys

    def _select_states(self, kptlist):
        """EE transition densities cannot define state-specific FNOs."""
        raise NotImplementedError(
            'EE FNO calculations require ref_state=None.')
