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

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.adc import uadc_ao2mo
from pyscf.adc import uadc_amplitudes
from pyscf.adc import uadc
from pyscf import __config__
from pyscf import df
from pyscf import scf
from pyscf.scf import hf_symm
from pyscf.data.nist import HARTREE2EV

class UADC2FNO(uadc.UADC):
    '''Unrestricted ADC-based frozen natural orbital (FNO) generator.
    The open-shell OSFNO variant follows P. Pokhilko, D. Izmodenov, and
    A. I. Krylov, J. Chem. Phys. 152, 034105 (2020).
    See :class:`pyscf.adc.radc_fno.RADC2FNO` for the common FNO attributes.

    Attributes:
        if_osfno : bool
            Truncate the alpha and beta virtual spaces as natural-orbital pairs
            from the SVD of the singlet density, always keeping the virtual
            partners of the singly occupied orbitals. Default is False.
        equal_nmo : bool
            When True, equalize the total retained MO count across spins
            (nocc_a + n_keep_a == nocc_b + n_keep_b) by keeping the next
            highest-occupation natural orbitals of the smaller spin before
            semicanonicalization and FNO-ADC(2) correction. Useful when
            passing truncated MOs to external CC solvers requiring rectangular
            (2, nao, nmo) mo_coeff arrays. Default is False.
        degen_tol : float
            Relative occupation gap tolerance for degeneracy-safe truncation
            (e.g., 1e-3). When > 0, the cutoff is never placed between two
            natural orbitals with |n[k-1] - n[k]| <= degen_tol * |n[k-1]|.
            Default is 0.0 (disabled).
    '''
    _keys = uadc.UADC._keys | {'delta_e', 'delta_e_corr', 'e_can', 'v_can', 'e_corr_can',
                               'mo_energy', 'rdm1_ss', 'ref_state', 'trans_guess',
                               'p_can', 'p_ssfno', 'delta_e_qp', 'is_qp', 'if_osfno',
                               'if_ref_qp', 'S_vir', 'w_guess_lost',
                               'equal_nmo', 'degen_tol', 'root_irreps'}

    def __init__(self, mf, frozen=0, mo_coeff=None, mo_occ=None, mo_energy=None, f_ov=None):
        super().__init__(mf, frozen, mo_coeff, mo_occ, mo_energy, f_ov)
        self.delta_e = None
        self.delta_e_corr = None
        self.delta_e_qp = None
        self.is_qp = 0.5
        self.e_can = None
        self.v_can = None
        self.p_can = None
        self.p_ssfno = None
        self.e_corr_can = None
        self.rdm1_ss = None
        self.ref_state = None
        self.if_ref_qp = False
        self.trans_guess = False
        self.if_osfno = False
        self.equal_nmo = False
        self.degen_tol = 0.0
        self.S_vir = None
        self.w_guess_lost = None
        self.ovl_guess = None
        self.root_irreps = None

    @staticmethod
    def _unpack_pairs(cblk, n):
        # packed antisymmetric pair coefficients -> full antisymmetric matrix
        p, q = np.tril_indices(n, k=-1)
        f = np.zeros(cblk.shape[:-1] + (n, n))
        f[..., p, q] = cblk
        f[..., q, p] = -cblk
        return f

    @staticmethod
    def _pack_pairs(f):
        p, q = np.tril_indices(f.shape[-1], k=-1)
        return f[..., p, q]

    def project_guess(self, v):
        if getattr(self, 'S_vir', None) is None:
            raise RuntimeError('project_guess requires make_fno to have been '
                               'called first (S_vir not set)')
        v = np.asarray(v)
        single = (v.ndim == 1)
        vcol = v.reshape(v.shape[0], -1)

        nocc_a, nocc_b = self._nocc
        nvir_a, nvir_b = self.nvir_a, self.nvir_b
        Sa, Sb = self.S_vir
        unpack, pack = self._unpack_pairs, self._pack_pairs

        if self.method_type == 'ip' and self.ncvs:
            ncvs = self.ncvs
            nval_a = nocc_a - ncvs
            nval_b = nocc_b - ncvs
            blocks = [(nvir_a, Sa, ncvs*(ncvs-1)//2),
                      (nvir_a, Sa, ncvs*nval_a),
                      (nvir_b, Sb, ncvs*ncvs),
                      (nvir_b, Sb, ncvs*nval_a),
                      (nvir_b, Sb, nval_b*ncvs),
                      (nvir_a, Sa, ncvs*ncvs),
                      (nvir_a, Sa, ncvs*nval_b),
                      (nvir_a, Sa, nval_a*ncvs),
                      (nvir_b, Sb, ncvs*(ncvs-1)//2),
                      (nvir_b, Sb, ncvs*nval_b)]

            def proj(vec):
                out = [vec[:2*ncvs]]
                s0 = 2*ncvs
                for nv, S, nh in blocks:
                    f0 = s0 + nv*nh
                    out.append(S.T.dot(vec[s0:f0].reshape(nv, -1)).reshape(-1))
                    s0 = f0
                return np.concatenate(out)

        elif self.method_type == 'ip':
            npa = nocc_a*(nocc_a-1)//2
            npb = nocc_b*(nocc_b-1)//2
            s_aaa = nocc_a + nocc_b
            f_aaa = s_aaa + nvir_a*npa
            s_bab, f_bab = f_aaa, f_aaa + nvir_b*nocc_a*nocc_b
            s_aba, f_aba = f_bab, f_bab + nvir_a*nocc_b*nocc_a
            s_bbb, f_bbb = f_aba, f_aba + nvir_b*npb

            def proj(vec):
                return np.concatenate([
                    vec[:s_aaa],
                    Sa.T.dot(vec[s_aaa:f_aaa].reshape(nvir_a, -1)).reshape(-1),
                    Sb.T.dot(vec[s_bab:f_bab].reshape(nvir_b, -1)).reshape(-1),
                    Sa.T.dot(vec[s_aba:f_aba].reshape(nvir_a, -1)).reshape(-1),
                    Sb.T.dot(vec[s_bbb:f_bbb].reshape(nvir_b, -1)).reshape(-1)])

        elif self.method_type == 'ea':
            vpa = nvir_a*(nvir_a-1)//2
            vpb = nvir_b*(nvir_b-1)//2
            s_b = nvir_a
            f_b = s_b + nvir_b
            s_aaa, f_aaa = f_b, f_b + nocc_a*vpa
            s_bab, f_bab = f_aaa, f_aaa + nocc_b*nvir_a*nvir_b
            s_aba, f_aba = f_bab, f_bab + nocc_a*nvir_b*nvir_a
            s_bbb, f_bbb = f_aba, f_aba + nocc_b*vpb

            def proj(vec):
                v2 = unpack(vec[s_aaa:f_aaa].reshape(nocc_a, -1), nvir_a)
                v3 = unpack(vec[s_bbb:f_bbb].reshape(nocc_b, -1), nvir_b)
                return np.concatenate([
                    Sa.T.dot(vec[:s_b]),
                    Sb.T.dot(vec[s_b:f_b]),
                    pack(Sa.T@v2@Sa).reshape(-1),
                    (Sa.T@vec[s_bab:f_bab].reshape(nocc_b, nvir_a, nvir_b)@Sb).reshape(-1),
                    (Sb.T@vec[s_aba:f_aba].reshape(nocc_a, nvir_b, nvir_a)@Sa).reshape(-1),
                    pack(Sb.T@v3@Sb).reshape(-1)])

        elif self.method_type == 'ee':
            npa = nocc_a*(nocc_a-1)//2
            npb = nocc_b*(nocc_b-1)//2
            vpa = nvir_a*(nvir_a-1)//2
            vpb = nvir_b*(nvir_b-1)//2
            nab = nocc_a*nocc_b*nvir_a*nvir_b
            s_b = nocc_a*nvir_a
            f_b = s_b + nocc_b*nvir_b
            s_aaaa, f_aaaa = f_b, f_b + npa*vpa
            s_ab, f_ab = f_aaaa, f_aaaa + nab
            s_bbbb, f_bbbb = f_ab, f_ab + npb*vpb

            def proj(vec):
                v2 = unpack(vec[s_aaaa:f_aaaa].reshape(npa, -1), nvir_a)
                v3 = unpack(vec[s_bbbb:f_bbbb].reshape(npb, -1), nvir_b)
                return np.concatenate([
                    vec[:s_b].reshape(nocc_a, -1).dot(Sa).reshape(-1),
                    vec[s_b:f_b].reshape(nocc_b, -1).dot(Sb).reshape(-1),
                    pack(Sa.T@v2@Sa).reshape(-1),
                    (Sa.T@vec[s_ab:f_ab].reshape(nocc_a, nocc_b, nvir_a, nvir_b)@Sb).reshape(-1),
                    pack(Sb.T@v3@Sb).reshape(-1)])

        else:
            raise NotImplementedError('project_guess for method_type = %s'
                                      % self.method_type)

        vps = [proj(vcol[:, r]) for r in range(vcol.shape[1])]
        raw = np.array([np.dot(x, x) for x in vps])
        w_lost = 1.0 - raw
        vps = [x/np.sqrt(r) if r > 0 else x for x, r in zip(vps, raw)]
        vp = vps[0] if single else np.column_stack(vps)
        return vp, w_lost

    def kernel_gs(self, eris=None, thresh = 1e-4, pct_occ=None, nvir_act=None):
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)
        logger.info(self, "generate fno with correction for the ground state")
        self.ref_state = None

        if not getattr(self, 'with_df', None) and not getattr(self._scf, 'with_df', None):
            self.if_naf = False

        self.make_ss_rdm1(if_gs=True)
        log.timer('make gs rdm1', *cput0)
        self.make_fno(self.rdm1_ss, thresh, pct_occ, nvir_act)
        log.timer('get frozen info', *cput0)
        self.compute_correction(self._scf, eris=eris, if_gs=True)

        log.timer('gs FNO', *cput0)

    def kernel(self, nroots=1, guess=None, eris=None, thresh = 1e-4, pct_occ=None, nvir_act=None):
        cput0 = (logger.process_clock(), logger.perf_counter())
        log = logger.Logger(self.stdout, self.verbose)
        if isinstance(nroots, dict):
            nroots_tot = sum(nr for nr in nroots.values() if nr > 0)
            if nroots_tot <= 0:
                raise ValueError("nroots dict must request at least one root")
        else:
            nroots_tot = nroots
        if self.ref_state is None or self.ref_state == 0:
            logger.info(self,"Do fno adc calculation")
        elif isinstance(self.ref_state, int) and 0<self.ref_state<=nroots_tot:
            logger.info(self,f"Do ss-fno adc calculation, the specic state is {self.ref_state}")
        elif isinstance(self.ref_state, (list, tuple)) and len(self.ref_state) > 0 and \
                all(isinstance(s, (int, np.integer)) and 0 < s <= nroots_tot for s in self.ref_state):
            logger.info(self, f"Do sa-fno adc calculation, the specic states are {list(self.ref_state)}")
        else:
            raise ValueError("ref_state should be an int or a non-empty list of ints in [1,nroots]")

        if not getattr(self, 'with_df', None) and not getattr(self._scf, 'with_df', None):
            self.if_naf = False

        self.make_ss_rdm1(nroots, guess)
        log.timer('make ss rdm1', *cput0)
        self.make_fno(self.rdm1_ss, thresh, pct_occ, nvir_act)
        log.timer('get frozen info', *cput0)

        if self.trans_guess and self.method_type in ('ip', 'ea', 'ee'):
            guess_proj, w_lost = self.project_guess(self.v_can)
            self.w_guess_lost = w_lost
            logger.info(self, "trans_guess: canonical guesses projected onto "
                        "the FNO basis; weight lost to frozen virtuals per root: %s",
                        np.array2string(w_lost, precision=4))
            self.compute_correction(self._scf, nroots, eris, guess=guess_proj)
        else:
            self.compute_correction(self._scf, nroots, eris, guess=guess)

        log.timer('es FNO', *cput0)

    @staticmethod
    def _slice_irrep_guess(guess, ir, pos, nr):
        if isinstance(guess, np.ndarray):
            return guess[:, pos:pos + nr]
        if isinstance(guess, dict):
            return guess.get(ir)
        return guess

    def compute_correction(self, mf, nroots=None, eris=None, guess=None, if_gs=False):
        adc_ssfno = uadc.UADC(mf, self.frozen, self.mo_coeff, mo_energy = self.mo_energy, f_ov = self.f_ov).set(
                                                        verbose = self.verbose,
                                                        method_type = self.method_type,method=self.method,
                                                        with_df = self.with_df,if_naf = self.if_naf,
                                                        thresh_naf = self.thresh_naf,naux = self.naux,
                                                        if_heri_eris = self.if_heri_eris,ncvs = self.ncvs,
                                                        approx_trans_moments = self.approx_trans_moments,
                                                        conv_tol = self.conv_tol,tol_residual = self.tol_residual,
                                                        max_space = self.max_space, max_cycle = self.max_cycle,
                                                        wfnsym = self.wfnsym)
        adc_ssfno.pick = self.pick
        if if_gs:
            _,_,_ = adc_ssfno.kernel_gs(eris)
        elif isinstance(nroots, dict):
            _es_fn = {'ee': adc_ssfno.ee_adc, 'ip': adc_ssfno.ip_adc,
                      'ea': adc_ssfno.ea_adc}[self.method_type.lower()]
            e_list, v_list, p_list = [], [], []
            pos = 0
            eris_fno = eris
            adc_ssfno.if_heri_eris = True
            for ir, nr in nroots.items():
                if nr <= 0:
                    continue
                g_ir = self._slice_irrep_guess(guess, ir, pos, nr)
                adc_ssfno.wfnsym = ir
                if pos == 0:
                    e_ir, v_ir, p_ir, _ = adc_ssfno.kernel(nr, g_ir, eris_fno)
                    eris_fno = adc_ssfno.eris
                else:
                    e_ir, v_ir, p_ir, _, _ = _es_fn(nr, g_ir, eris_fno)
                e_list.append(np.atleast_1d(e_ir))
                v_list.append(v_ir.reshape(-1, nr))
                if p_ir is not None:
                    p_list.append(np.atleast_1d(p_ir))
                pos += nr
            adc_ssfno.wfnsym = self.wfnsym
            adc_ssfno.if_heri_eris = self.if_heri_eris
            if not self.if_heri_eris:
                adc_ssfno.eris = None
            self.e_ssfno = np.concatenate(e_list)
            self.v_ssfno = np.hstack(v_list)
            self.p_ssfno = np.concatenate(p_list) if p_list else None
            self.delta_e = self.e_can - self.e_ssfno
        else:
            self.e_ssfno,self.v_ssfno,self.p_ssfno,_ = adc_ssfno.kernel(nroots,guess,eris)
            self.ovl_guess = adc_ssfno.ovl_guess
            self.delta_e = self.e_can - self.e_ssfno
            if self.if_ref_qp and self.method_type in ('ip', 'ea'):
                mask_fno = self.p_ssfno > self.is_qp
                mask_can = self.p_can > self.is_qp
                e_can_qp = self.e_can[mask_can]
                e_ssfno_qp = self.e_ssfno[mask_fno]
                n_qp = min(len(e_can_qp), len(e_ssfno_qp))
                self.delta_e_qp = e_can_qp[:n_qp] - e_ssfno_qp[:n_qp]
        self.naux = adc_ssfno.naux
        self.eris = adc_ssfno.eris
        self.delta_e_corr = self.e_corr_can - adc_ssfno.e_corr

    def correct(self, e):
        """Additively-corrected excitation energies e + delta_e."""
        return e + self.delta_e

    def correct_corr(self, e):
        """Additively-corrected correlation energy e + delta_e_corr."""
        return e + self.delta_e_corr

    def make_ss_rdm1(self,nroots=None,guess=None,if_gs=False):
        heri_tmp = self.if_heri_eris
        self.if_heri_eris = False
        pick_tmp = self.pick
        self.pick = None
        rdm1_es = None
        if if_gs:
            _,_,_ = uadc.UADC.kernel_gs(self)
        elif isinstance(nroots, dict):
            if not self.mol.symmetry:
                raise ValueError("dict nroots requires mol.symmetry to be enabled")
            mt = self.method_type.lower()
            if mt not in ('ee', 'ip', 'ea') or self.ncvs:
                raise NotImplementedError("dict nroots is currently supported only for non-CVS EE/IP/EA-ADC")
            _es_fn = {'ee': self.ee_adc, 'ip': self.ip_adc, 'ea': self.ea_adc}[mt]
            wfnsym_tmp = self.wfnsym
            e_list, v_list, p_list, root_irreps = [], [], [], []
            need_es_rdm1 = self.ref_state is not None and self.ref_state != 0
            rdm1_es_a_all, rdm1_es_b_all = [], []
            pos = 0
            eris_can = None
            self.if_heri_eris = True
            for ir, nr in nroots.items():
                if nr <= 0:
                    continue
                g_ir = self._slice_irrep_guess(guess, ir, pos, nr)
                self.wfnsym = ir
                if pos == 0:
                    e_ir, v_ir, p_ir, _ = uadc.UADC.kernel(self, nr, g_ir)
                    eris_can = self.eris
                else:
                    e_ir, v_ir, p_ir, _, adc_es = _es_fn(nr, g_ir, eris_can)
                    self._adc_es = adc_es
                e_list.append(np.atleast_1d(e_ir))
                v_list.append(v_ir.reshape(-1, nr))
                if p_ir is not None:
                    p_list.append(np.atleast_1d(p_ir))
                root_irreps.extend([ir] * nr)
                if need_es_rdm1:
                    r_a, r_b = self.make_rdm1(ao_repr=self.if_osfno)
                    rdm1_es_a_all.extend(r_a)
                    rdm1_es_b_all.extend(r_b)
                pos += nr
            self.wfnsym = wfnsym_tmp
            self.eris = None
            self.e_can = np.concatenate(e_list)
            self.v_can = np.hstack(v_list)
            self.p_can = np.concatenate(p_list) if p_list else None
            self.root_irreps = root_irreps
            if need_es_rdm1:
                rdm1_es = (rdm1_es_a_all, rdm1_es_b_all)
        else:
            self.e_can,self.v_can,self.p_can,_ = uadc.UADC.kernel(self,nroots,guess)
            self.root_irreps = ([self.wfnsym] * nroots
                                if self.wfnsym is not None else None)
        self.pick = pick_tmp
        self.if_heri_eris = heri_tmp
        rdm1_gs = self.make_ref_rdm1(ao_repr=self.if_osfno)
        self.e_corr_can = self.e_corr
        if self.ref_state is not None and self.ref_state != 0:
            rdm1_gs_a = rdm1_gs[0]
            rdm1_gs_b = rdm1_gs[1]
            if rdm1_es is None:
                rdm1_es = self.make_rdm1(ao_repr=self.if_osfno)
            if isinstance(self.ref_state, (list, tuple, np.ndarray)):
                if self.if_ref_qp and self.method_type in ('ip', 'ea'):
                    qp_idx = np.where(self.p_can > self.is_qp)[0]
                    states = [qp_idx[s - 1] for s in self.ref_state]
                else:
                    states = [s - 1 for s in self.ref_state]
                rdm1_es_a = np.mean([rdm1_es[0][st] for st in states], axis=0)
                rdm1_es_b = np.mean([rdm1_es[1][st] for st in states], axis=0)
            else:
                if self.if_ref_qp and self.method_type in ('ip', 'ea'):
                    qp_idx = np.where(self.p_can > self.is_qp)[0]
                    state = qp_idx[self.ref_state - 1]
                else:
                    state = self.ref_state - 1
                rdm1_es_a = rdm1_es[0][state]
                rdm1_es_b = rdm1_es[1][state]
            self.rdm1_ss = (rdm1_es_a + rdm1_gs_a, rdm1_es_b + rdm1_gs_b)
        else:
            self.rdm1_ss = rdm1_gs
        self.t1 = self.t2 = self._adc_es = None

    def make_fno(self, rdm1_ss, thresh, pct_occ, nvir_act):
        nocc_a = self._scf.nelec[0]
        nocc_b = self._scf.nelec[1]
        mo_energy_a = self.mo_energy_hf[0]
        mo_energy_b = self.mo_energy_hf[1]
        mo_a_coeff = self.mo_coeff_hf[0]
        mo_b_coeff = self.mo_coeff_hf[1]
        masks = self._mo_splitter()
        mask_a = masks[0]
        mask_b = masks[1]
        rdm1_ss_a = rdm1_ss[0]
        rdm1_ss_b = rdm1_ss[1]
        moeoccfrz0_a, moeocc_a, moevir_a, moevirfrz0_a = [mo_energy_a[m] for m in mask_a]
        orboccfrz0_a, orbocc_a, orbvir_a, orbvirfrz0_a = [mo_a_coeff[:,m] for m in mask_a]
        moeoccfrz0_b, moeocc_b, moevir_b, moevirfrz0_b = [mo_energy_b[m] for m in mask_b]
        orboccfrz0_b, orbocc_b, orbvir_b, orbvirfrz0_b = [mo_b_coeff[:,m] for m in mask_b]

        def _snap_degen(occ, n_keep, tol):
            if tol <= 0.0:
                return n_keep
            while 0 < n_keep < len(occ):
                denom = max(abs(occ[n_keep - 1]), 1e-12)
                if abs(occ[n_keep - 1] - occ[n_keep]) <= tol * denom:
                    n_keep += 1
                else:
                    break
            return n_keep

        def _block_eigh(mat, ir_ids, descending=False):
            evals = np.empty(mat.shape[0])
            evecs = np.zeros_like(mat)
            for ir in np.unique(ir_ids):
                idx_ir = np.where(ir_ids == ir)[0]
                ev, uv = np.linalg.eigh(mat[np.ix_(idx_ir, idx_ir)])
                evals[idx_ir] = ev
                evecs[np.ix_(idx_ir, idx_ir)] = uv
            order = np.argsort(evals)[::-1] if descending else np.argsort(evals)
            return evals[order], evecs[:, order], order

        use_sym = bool(self.mol.symmetry) and not self.if_osfno
        if use_sym:
            s_ao = self._scf.get_ovlp()
            orbsym_a = np.asarray(hf_symm.get_orbsym(self.mol, mo_a_coeff, s=s_ao))
            orbsym_b = np.asarray(hf_symm.get_orbsym(self.mol, mo_b_coeff, s=s_ao))
            sym_occfrz0_a, sym_occ_a, sym_vir_a, sym_virfrz0_a = [orbsym_a[m] for m in mask_a]
            sym_occfrz0_b, sym_occ_b, sym_vir_b, sym_virfrz0_b = [orbsym_b[m] for m in mask_b]

        if self.if_osfno:
            # Open-shell FNO, J. Chem. Phys. 152, 034105 (2020)
            ovlp_ao = self._scf.get_ovlp()

            if nocc_a >= nocc_b:
                ovlp_oV = orbocc_a.T.dot(ovlp_ao).dot(orbvir_b)
                _, s_sv, Vh_sv = np.linalg.svd(ovlp_oV)
                B_a = np.eye(orbvir_a.shape[1])
                B_b = Vh_sv.T
            else:
                ovlp_Ov = orbocc_b.T.dot(ovlp_ao).dot(orbvir_a)
                _, s_sv, Vh_sv = np.linalg.svd(ovlp_Ov)
                B_a = Vh_sv.T
                B_b = np.eye(orbvir_b.shape[1])

            # remaining singular values are spin polarisation (sum of squares = Delta<S^2>).
            k_os = abs(nocc_a - nocc_b)
            logger.debug(self, "OSFNO overlap singular values: %s", s_sv)
            paired = s_sv[k_os:]
            max_paired = float(paired[0]) if len(paired) else 0.0
            logger.info(self, "OSFNO: %d open-shell partner virtuals (|nocc_a - nocc_b|); "
                        "max paired singular value = %.3f (s^2 = %.3f)",
                        k_os, max_paired, max_paired ** 2)

            # singlet part of the state density in the AO basis
            rdm1_s_ao = 0.5 * (rdm1_ss_a + rdm1_ss_b)

            if nocc_a >= nocc_b:
                tilde_vir_a = orbvir_a
                tilde_vir_b = orbvir_b.dot(B_b[:, k_os:])
            else:
                tilde_vir_a = orbvir_a.dot(B_a[:, k_os:])
                tilde_vir_b = orbvir_b

            rdm1_vV = tilde_vir_a.T.dot(ovlp_ao).dot(rdm1_s_ao).dot(ovlp_ao).dot(tilde_vir_b)
            V_a, n, Vh_b = np.linalg.svd(rdm1_vV)
            V_b = Vh_b.T

            if nvir_act is None:
                if pct_occ is None:
                    T = n > thresh
                else:
                    cumsum = np.cumsum(n/np.sum(n))
                    T = np.array([c <= pct_occ or np.isclose(c, pct_occ) for c in cumsum])
            else:
                T = np.array([i < nvir_act for i in range(len(n))])
            if not T.any():
                logger.warn(self, "All virtual NO pairs were requested to be frozen.\n"
                            "At least one pair must be retained for ADC calculations.\n"
                            "Keeping one pair automatically.")
                T[0] = True

            n_keep = int(np.sum(T))
            if self.degen_tol > 0.0 and n_keep < len(n):
                n_keep_new = _snap_degen(n, n_keep, self.degen_tol)
                if n_keep_new != n_keep:
                    logger.info(self, "OSFNO make_fno adjusted n_keep (degen_tol=%g): %d -> %d",
                                self.degen_tol, n_keep, n_keep_new)
                    n_keep = n_keep_new
                    T[:n_keep] = True
            idx = np.argsort(~T, kind='stable')

            if nocc_a >= nocc_b:
                V_trunc_a = V_a[:, idx]
                n_keep_a = n_keep
                V_trunc_b = np.hstack((B_b[:, :k_os], B_b[:, k_os:].dot(V_b[:, idx])))
                n_keep_b = k_os + n_keep
            else:
                V_trunc_b = V_b[:, idx]
                n_keep_b = n_keep
                V_trunc_a = np.hstack((B_a[:, :k_os], B_a[:, k_os:].dot(V_a[:, idx])))
                n_keep_a = k_os + n_keep

        else:
            vir_a, vir_b = mask_a[2], mask_b[2]
            if use_sym:
                n_a, V_trunc_a, ord_a = _block_eigh(
                    rdm1_ss_a[np.ix_(vir_a, vir_a)], sym_vir_a, descending=True)
                sym_no_a = sym_vir_a[ord_a]
                n_b, V_trunc_b, ord_b = _block_eigh(
                    rdm1_ss_b[np.ix_(vir_b, vir_b)], sym_vir_b, descending=True)
                sym_no_b = sym_vir_b[ord_b]
            else:
                n_a, V_a = np.linalg.eigh(rdm1_ss_a[np.ix_(vir_a, vir_a)])
                idx = np.argsort(n_a)[::-1]
                n_a, V_trunc_a = n_a[idx], V_a[:, idx]

                n_b, V_b = np.linalg.eigh(rdm1_ss_b[np.ix_(vir_b, vir_b)])
                idx = np.argsort(n_b)[::-1]
                n_b, V_trunc_b = n_b[idx], V_b[:, idx]

            if nvir_act is None:
                if pct_occ is None:
                    T_a = n_a > thresh
                    T_b = n_b > thresh
                else:
                    cumsum_a = np.cumsum(n_a/np.sum(n_a))
                    cumsum_b = np.cumsum(n_b/np.sum(n_b))
                    T_a = np.array([c <= pct_occ or np.isclose(c, pct_occ) for c in cumsum_a])
                    T_b = np.array([c <= pct_occ or np.isclose(c, pct_occ) for c in cumsum_b])
            else:
                T_a = np.array([i < nvir_act for i in range(len(n_a))])
                T_b = np.array([i < nvir_act for i in range(len(n_b))])

            if not T_a.any() or not T_b.any():
                logger.warn(self, "All virtual natural orbitals of one spin were "
                            "requested to be frozen.\nAt least one virtual must be "
                            "retained for ADC calculations.\nKeeping one automatically.")
                if not T_a.any():
                    T_a[0] = True
                if not T_b.any():
                    T_b[0] = True

            n_keep_a = int(np.sum(T_a))
            n_keep_b = int(np.sum(T_b))
            n_keep_a0, n_keep_b0 = n_keep_a, n_keep_b
            n_keep_a = _snap_degen(n_a, n_keep_a, self.degen_tol)
            n_keep_b = _snap_degen(n_b, n_keep_b, self.degen_tol)
            if self.equal_nmo:
                while (nocc_a + n_keep_a) != (nocc_b + n_keep_b):
                    n_tot = max(nocc_a + n_keep_a, nocc_b + n_keep_b)
                    na_req = min(len(n_a), n_tot - nocc_a)
                    nb_req = min(len(n_b), n_tot - nocc_b)
                    if na_req == n_keep_a and nb_req == n_keep_b:
                        break
                    n_keep_a = _snap_degen(n_a, na_req, self.degen_tol)
                    n_keep_b = _snap_degen(n_b, nb_req, self.degen_tol)
            if (n_keep_a, n_keep_b) != (n_keep_a0, n_keep_b0):
                logger.info(
                    self, "make_fno adjusted n_keep (degen_tol=%g, equal_nmo=%s): "
                    "(%d, %d) -> (%d, %d)",
                    self.degen_tol, self.equal_nmo,
                    n_keep_a0, n_keep_b0, n_keep_a, n_keep_b)

        F_can_a = np.diag(moevir_a)
        F_can_b = np.diag(moevir_b)
        F_trunc_a = V_trunc_a.T.dot(F_can_a).dot(V_trunc_a)
        F_trunc_b = V_trunc_b.T.dot(F_can_b).dot(V_trunc_b)
        if use_sym:
            e_trunc_a, Z_trunc_a, zord_a = _block_eigh(
                F_trunc_a[:n_keep_a, :n_keep_a], sym_no_a[:n_keep_a], descending=False)
            e_trunc_b, Z_trunc_b, zord_b = _block_eigh(
                F_trunc_b[:n_keep_b, :n_keep_b], sym_no_b[:n_keep_b], descending=False)
            sym_vir_act_a = sym_no_a[:n_keep_a][zord_a]
            sym_vir_act_b = sym_no_b[:n_keep_b][zord_b]
            sym_vir_fro_a = sym_no_a[n_keep_a:]
            sym_vir_fro_b = sym_no_b[n_keep_b:]
        else:
            e_trunc_a, Z_trunc_a = np.linalg.eigh(F_trunc_a[:n_keep_a, :n_keep_a])
            e_trunc_b, Z_trunc_b = np.linalg.eigh(F_trunc_b[:n_keep_b, :n_keep_b])
        e_fro_a = np.diagonal(F_trunc_a[n_keep_a:, n_keep_a:]).copy()
        e_fro_b = np.diagonal(F_trunc_b[n_keep_b:, n_keep_b:]).copy()

        self.S_vir = (V_trunc_a[:, :n_keep_a].dot(Z_trunc_a),
                      V_trunc_b[:, :n_keep_b].dot(Z_trunc_b))
        U_vir_act_a = orbvir_a.dot(self.S_vir[0])
        U_vir_act_b = orbvir_b.dot(self.S_vir[1])
        U_vir_fro_a = orbvir_a.dot(V_trunc_a[:, n_keep_a:])
        U_vir_fro_b = orbvir_b.dot(V_trunc_b[:, n_keep_b:])

        no_comp_a = (orboccfrz0_a,orbocc_a,U_vir_act_a,U_vir_fro_a,orbvirfrz0_a)
        no_e_comp_a = (moeoccfrz0_a, moeocc_a, e_trunc_a, e_fro_a, moevirfrz0_a)
        no_coeff_a = np.hstack(no_comp_a)
        no_energy_a = np.hstack(no_e_comp_a)
        nocc_loc_a = np.cumsum([0]+[x.shape[1] for x in no_comp_a]).astype(int)
        no_frozen_a = np.hstack((np.arange(nocc_loc_a[0], nocc_loc_a[1]),
                                np.arange(nocc_loc_a[3], nocc_loc_a[5]))).astype(int)

        no_comp_b = (orboccfrz0_b,orbocc_b,U_vir_act_b,U_vir_fro_b,orbvirfrz0_b)
        no_e_comp_b = (moeoccfrz0_b, moeocc_b, e_trunc_b, e_fro_b, moevirfrz0_b)
        no_coeff_b = np.hstack(no_comp_b)
        no_energy_b = np.hstack(no_e_comp_b)
        nocc_loc_b = np.cumsum([0]+[x.shape[1] for x in no_comp_b]).astype(int)
        no_frozen_b = np.hstack((np.arange(nocc_loc_b[0], nocc_loc_b[1]),
                                np.arange(nocc_loc_b[3], nocc_loc_b[5]))).astype(int)

        if use_sym:
            no_coeff_a = lib.tag_array(no_coeff_a, orbsym=np.hstack(
                (sym_occfrz0_a, sym_occ_a, sym_vir_act_a, sym_vir_fro_a, sym_virfrz0_a)))
            no_coeff_b = lib.tag_array(no_coeff_b, orbsym=np.hstack(
                (sym_occfrz0_b, sym_occ_b, sym_vir_act_b, sym_vir_fro_b, sym_virfrz0_b)))

        no_coeff = (no_coeff_a,no_coeff_b)
        no_energy = (no_energy_a,no_energy_b)
        no_frozen = (no_frozen_a,no_frozen_b)

        if isinstance(self._scf, scf.rohf.ROHF):
            f_ov_a, f_ov_b = self.f_ov
            f_ov_a = f_ov_a.dot(V_trunc_a[:,:n_keep_a]).dot(Z_trunc_a)
            f_ov_b = f_ov_b.dot(V_trunc_b[:,:n_keep_b]).dot(Z_trunc_b)
            f_ov = (f_ov_a,f_ov_b)
            self.mo_coeff,self.mo_energy,self.frozen,self.f_ov = no_coeff,no_energy,no_frozen,f_ov
        else:
            self.mo_coeff,self.mo_energy,self.frozen = no_coeff,no_energy,no_frozen
