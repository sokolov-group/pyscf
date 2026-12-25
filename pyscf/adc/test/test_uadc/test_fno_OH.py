# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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

import unittest
import numpy as np
from pyscf import gto
from pyscf import scf
from pyscf import symm
from pyscf import adc
from pyscf.adc.uadc_ea import get_spin_square as get_spin_square_ea
from pyscf.adc.uadc_ee import get_spin_square as get_spin_square_ee
from pyscf.adc.uadc_ip import get_spin_square as get_spin_square_ip

def setUpModule():
    global mol, mf
    mol = gto.Mole()
    mol.atom = [
        ['O', (0., 0., 0.)],
        ['H', (0., 0., 0.9697)],]
    mol.basis = 'cc-pvdz'
    mol.verbose = 0
    mol.spin = 1
    mol.build()
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()

def tearDownModule():
    global mol, mf
    del mol, mf

class KnownValues(unittest.TestCase):

    def test_fno_gs(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0)
        ADCFG.kernel_gs(pct_occ=0.95)

        self.assertAlmostEqual(ADCFG.e_corr_can, -0.1509990493, 6)
        self.assertAlmostEqual(ADCFG.delta_e_corr, -0.0233741322, 6)
        self.assertEqual(len(ADCFG.frozen[0]), 6)
        self.assertEqual(len(ADCFG.frozen[1]), 7)

    def test_osfno_gs(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0)
        ADCFG.if_osfno = True
        ADCFG.kernel_gs(pct_occ=0.95)

        self.assertAlmostEqual(ADCFG.delta_e_corr, -0.02411954825794535, 6)
        self.assertEqual(len(ADCFG.frozen[0]), 6)
        self.assertEqual(len(ADCFG.frozen[1]), 6)

        myadc = adc.UADC(mf, ADCFG.frozen, ADCFG.mo_coeff, ADCFG.mo_occ,
                         ADCFG.mo_energy)
        self.assertEqual(myadc.nvir_b - myadc.nvir_a, 1)

    def test_osfno_ea(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0, method_type='ea')
        ADCFG.if_osfno = True
        ADCFG.kernel(nroots=3, pct_occ=0.90)

        myadc = adc.UADC(mf, ADCFG.frozen, ADCFG.mo_coeff, ADCFG.mo_occ,
                         ADCFG.mo_energy)
        myadc.verbose = 0
        myadc.method = 'adc(3)'
        myadc.method_type = 'ea'
        e,v,p,x = myadc.kernel(nroots=3)
        spin = get_spin_square_ea(myadc._adc_es)[0]

        e = ADCFG.correct(e)
        self.assertAlmostEqual(e[0], 0.03537897357146364, 6)
        self.assertAlmostEqual(e[1], 0.17562823532991234, 6)
        self.assertAlmostEqual(e[2], 0.17190069948515452, 6)

        self.assertAlmostEqual(spin[0], 0.0029740522177679196 , 4)
        self.assertAlmostEqual(spin[1], 2.0016186486626126 , 4)
        self.assertAlmostEqual(spin[2], 1.8460273367035338 , 4)

        self.assertEqual(len(ADCFG.frozen[0]), 7)
        self.assertEqual(len(ADCFG.frozen[1]), 7)
        self.assertEqual(myadc.nvir_b - myadc.nvir_a, 1)

    def test_ssfno_ee(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0, method_type='ee', ref_state=1)
        ADCFG.kernel(nroots=3, thresh=1e-3)

        myadc = adc.UADC(mf, ADCFG.frozen, ADCFG.mo_coeff, ADCFG.mo_occ,
                         ADCFG.mo_energy)
        myadc.verbose = 0
        myadc.method = 'adc(3)'
        myadc.method_type = 'ee'
        myadc.conv_tol = 1e-8
        myadc.tol_residual = 1e-6
        e,v,p,x = myadc.kernel(nroots=3)
        spin = get_spin_square_ee(myadc._adc_es)[0]

        e = ADCFG.correct(e)
        self.assertAlmostEqual(e[0], -0.0017148008, 6)
        self.assertAlmostEqual(e[1],  0.1578325448, 6)
        self.assertAlmostEqual(e[2],  0.2538784631, 6)

        self.assertAlmostEqual(spin[0], 0.75030931 , 4)
        self.assertAlmostEqual(spin[1], 0.75024453 , 4)
        self.assertAlmostEqual(spin[2], 3.69251854 , 4)

        self.assertEqual(len(ADCFG.frozen[0]), 5)
        self.assertEqual(len(ADCFG.frozen[1]), 5)
        self.assertAlmostEqual(ADCFG.delta_e_corr, -0.0095566166, 6)

    def test_safno_ee(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0, method_type='ee', ref_state=[1, 2])
        ADCFG.kernel(nroots=3, thresh=1e-3)

        myadc = adc.UADC(mf, ADCFG.frozen, ADCFG.mo_coeff, ADCFG.mo_occ,
                         ADCFG.mo_energy)
        myadc.verbose = 0
        myadc.method = 'adc(3)'
        myadc.method_type = 'ee'
        myadc.conv_tol = 1e-8
        myadc.tol_residual = 1e-6
        e,v,p,x = myadc.kernel(nroots=3)
        spin = get_spin_square_ee(myadc._adc_es)[0]

        e = ADCFG.correct(e)
        self.assertAlmostEqual(e[0], -0.0017045359, 6)
        self.assertAlmostEqual(e[1],  0.1578427776, 6)
        self.assertAlmostEqual(e[2],  0.2556906733, 6)

        self.assertAlmostEqual(spin[0], 0.75035748 , 4)
        self.assertAlmostEqual(spin[1], 0.75026957 , 4)
        self.assertAlmostEqual(spin[2], 3.69065969 , 4)

        self.assertEqual(len(ADCFG.frozen[0]), 5)
        self.assertEqual(len(ADCFG.frozen[1]), 5)
        self.assertAlmostEqual(ADCFG.delta_e_corr, -0.0093650964, 6)

    def test_ssfno_ip_trans_guess(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0, method_type='ip', ref_state=1)
        ADCFG.trans_guess = True
        ADCFG.kernel(nroots=3, pct_occ=0.90)

        myadc = adc.UADC(mf, ADCFG.frozen, ADCFG.mo_coeff, ADCFG.mo_occ,
                         ADCFG.mo_energy)
        myadc.verbose = 0
        myadc.method = 'adc(3)'
        myadc.method_type = 'ip'
        myadc.conv_tol = 1e-8
        myadc.tol_residual = 1e-6
        e,v,p,x = myadc.kernel(nroots=3, guess=ADCFG.v_ssfno)
        spin = get_spin_square_ip(myadc._adc_es)[0]

        e = ADCFG.correct(e)
        self.assertAlmostEqual(e[0], 0.4583022367, 6)
        self.assertAlmostEqual(e[1], 0.4758405834, 6)
        self.assertAlmostEqual(e[2], 0.5852997495, 6)

        self.assertAlmostEqual(p[0], 0.9469320682829698, 6)
        self.assertAlmostEqual(p[1], 0.7279886532759127, 6)
        self.assertAlmostEqual(p[2], 0.21914471835629923, 6)

        self.assertAlmostEqual(spin[0], 2.00184751 , 4)
        self.assertAlmostEqual(spin[1], 1.81988374 , 4)
        self.assertAlmostEqual(spin[2], 0.19717758 , 4)

        self.assertEqual(len(ADCFG.frozen[0]), 8)
        self.assertEqual(len(ADCFG.frozen[1]), 10)
        self.assertAlmostEqual(ADCFG.delta_e_corr, -0.0564949471, 6)

    def test_ssfno_ea(self):
        ADCFG = adc.ADC2FNO(mf).set(verbose=0, method_type='ea', ref_state=1)
        ADCFG.kernel(nroots=3, thresh=1e-3)

        myadc = adc.UADC(mf, ADCFG.frozen, ADCFG.mo_coeff, ADCFG.mo_occ,
                         ADCFG.mo_energy)
        myadc.verbose = 0
        myadc.method = 'adc(3)'
        myadc.method_type = 'ea'
        e,v,p,x = myadc.kernel(nroots=3)
        spin = get_spin_square_ea(myadc._adc_es)[0]

        e = ADCFG.correct(e)
        self.assertAlmostEqual(e[0], 0.0377227177, 6)
        self.assertAlmostEqual(e[1], 0.174180062, 6)
        self.assertAlmostEqual(e[2], 0.1767330484, 6)

        self.assertAlmostEqual(spin[0], 0.00163859 , 4)
        self.assertAlmostEqual(spin[1], 1.76990593 , 4)
        self.assertAlmostEqual(spin[2], 2.00008495 , 4)

        self.assertEqual(len(ADCFG.frozen[0]), 5)
        self.assertEqual(len(ADCFG.frozen[1]), 5)
        self.assertAlmostEqual(ADCFG.delta_e_corr, -0.0103985555, 6)

    def test_rohf_fno_metric_and_energy(self):
        # ROHF-derived FNOs retain orthonormality and recover the canonical
        # ADC(2) correlation energy after the frozen-space correction.
        mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', charge=1, spin=1,
                    basis='sto-3g', verbose=0)
        mf = scf.ROHF(mol).run(conv_tol=1e-12)
        canonical = adc.ADC(mf)
        canonical.method = 'adc(2)'
        canonical.kernel_gs()
        overlap = mf.get_ovlp()
        for spin_adapted in (False, True):
            with self.subTest(open_shell_fno=spin_adapted):
                natural = adc.ADC2FNO(mf)
                natural.if_osfno = spin_adapted
                natural.kernel_gs(pct_occ=.9)
                self.assertTrue(any(len(frozen) for frozen in natural.frozen))
                for coeff in natural.mo_coeff:
                    np.testing.assert_allclose(coeff.T@overlap@coeff, np.eye(mol.nao), atol=1e-10)
                reduced = adc.UADC(mf, natural.frozen, natural.mo_coeff, natural.mo_occ,
                                   natural.mo_energy, natural.f_ov)
                reduced.method = 'adc(2)'
                reduced.kernel_gs()
                self.assertAlmostEqual(natural.correct_corr(reduced.e_corr), canonical.e_corr, places=9)

    def test_safno_ee_symmetry(self):
        # Symmetry-preserving SA-FNO and per-irrep wfnsym EE-UADC on OH (C2v).
        mol_sym = gto.M(atom='O 0 0 0; H 0 0 0.9697', basis='cc-pvdz',
                        spin=1, symmetry='C2v', verbose=0)
        mf_sym = scf.ROHF(mol_sym).set(conv_tol=1e-12)
        mf_sym.irrep_nelec = {'A1': (3, 3), 'B1': (1, 1), 'B2': (1, 0)}
        mf_sym.kernel()
        self.assertTrue(mf_sym.converged)

        nroots = {'A1': 1, 'A2': 1, 'B1': 1, 'B2': 1}
        ADCFG = adc.ADC2FNO(mf_sym, frozen=(1, 1)).set(
            verbose=0, method_type='ee', ref_state=[1, 2, 3, 4],
            trans_guess=True, equal_nmo=True, degen_tol=1e-3)
        ADCFG.kernel(nroots=nroots, thresh=1e-3)

        self.assertEqual(ADCFG.root_irreps, ['A1', 'A2', 'B1', 'B2'])
        ovlp = mf_sym.get_ovlp()
        for coeff in ADCFG.mo_coeff:
            orbsym = symm.label_orb_symm(
                mol_sym, mol_sym.irrep_id, mol_sym.symm_orb, coeff, s=ovlp, check=True)
            np.testing.assert_array_equal(coeff.orbsym, orbsym)
        mask_a, mask_b = ADCFG.get_frozen_mask()
        self.assertEqual(int(np.sum(mask_a)), int(np.sum(mask_b)))

        # Per-irrep UADC(2) in the truncated FNO basis recovers canonical ADC(2) via delta_e.
        pos = 0
        for ir, nr in nroots.items():
            myadc = adc.UADC(mf_sym, ADCFG.frozen, ADCFG.mo_coeff,
                             mo_energy=ADCFG.mo_energy, f_ov=ADCFG.f_ov)
            myadc.verbose = 0
            myadc.method = 'adc(2)'
            myadc.method_type = 'ee'
            myadc.wfnsym = ir
            np.testing.assert_array_equal(myadc.mo_coeff[0].orbsym, ADCFG.mo_coeff[0].orbsym[mask_a])
            np.testing.assert_array_equal(myadc.mo_coeff[1].orbsym, ADCFG.mo_coeff[1].orbsym[mask_b])
            e_ir, _, _, _ = myadc.kernel(nroots=nr, guess=ADCFG.v_ssfno[:, pos:pos + nr])
            np.testing.assert_allclose(
                np.atleast_1d(e_ir) + ADCFG.delta_e[pos:pos + nr],
                ADCFG.e_can[pos:pos + nr], atol=1e-7)
            pos += nr

    def test_safno_ip_ea_symmetry(self):
        # Symmetry-preserving SA-FNO and wfnsym IP/EA-UADC on OH (C2v, SOMO in B2).
        mol_sym = gto.M(atom='O 0 0 0; H 0 0 0.9697', basis='aug-cc-pvdz',
                        spin=1, symmetry='C2v', verbose=0)
        mf_sym = scf.ROHF(mol_sym).set(conv_tol=1e-12)
        mf_sym.irrep_nelec = {'A1': (3, 3), 'B1': (1, 1), 'B2': (1, 0)}
        mf_sym.kernel()
        self.assertTrue(mf_sym.converged)
        ovlp = mf_sym.get_ovlp()

        # 1. Scalar wfnsym='B2' EA targets the bound OH- (1A1) state and matches unmasked EA-UADC(2).
        adc_ref = adc.UADC(mf_sym, frozen=(1, 1)).set(verbose=0, method='adc(2)', method_type='ea')
        e_ref, _, _, _ = adc_ref.kernel(nroots=3)

        adcfg_ea = adc.ADC2FNO(mf_sym, frozen=(1, 1)).set(
            verbose=0, method_type='ea', ref_state=[1], trans_guess=True, pick=True)
        adcfg_ea.wfnsym = 'B2'
        adcfg_ea.kernel(nroots=1, thresh=1e-3)
        self.assertEqual(adcfg_ea.root_irreps, ['B2'])
        np.testing.assert_allclose(adcfg_ea.e_can[0], e_ref[0], atol=1e-7)
        myadc_ea = adc.UADC(mf_sym, adcfg_ea.frozen, adcfg_ea.mo_coeff,
                            mo_energy=adcfg_ea.mo_energy, f_ov=adcfg_ea.f_ov).set(
            verbose=0, method='adc(2)', method_type='ea', wfnsym='B2', pick=True)
        e_ea, v_ea, _, _ = myadc_ea.kernel(nroots=1, guess=adcfg_ea.v_ssfno)
        myadc_ea.analyze()
        np.testing.assert_allclose(adcfg_ea.correct(e_ea), adcfg_ea.e_can, atol=1e-7)
        mask_ea = myadc_ea._adc_es.get_sym_mask('B2')
        self.assertAlmostEqual(float(np.linalg.norm(v_ea[~mask_ea])), 0.0, places=12)

        # 2. Dict nroots across irreps for both IP and EA (also checked against unmasked ADC(2)).
        for mt, nroots in (('ip', {'A1': 1, 'B1': 1, 'B2': 1}),
                           ('ea', {'A1': 1, 'B1': 1, 'B2': 1})):
            ref = adc.UADC(mf_sym, frozen=(1, 1)).set(verbose=0, method='adc(2)', method_type=mt)
            e_all, _, _, _ = ref.kernel(nroots=10)

            ADCFG = adc.ADC2FNO(mf_sym, frozen=(1, 1)).set(
                verbose=0, method_type=mt, ref_state=[1, 2, 3],
                trans_guess=True, equal_nmo=True, degen_tol=1e-3)
            ADCFG.kernel(nroots=nroots, thresh=1e-3)
            self.assertEqual(ADCFG.root_irreps, ['A1', 'B1', 'B2'])
            for coeff in ADCFG.mo_coeff:
                orbsym = symm.label_orb_symm(
                    mol_sym, mol_sym.irrep_id, mol_sym.symm_orb, coeff, s=ovlp, check=True)
                np.testing.assert_array_equal(coeff.orbsym, orbsym)

            # Each symmetry-masked canonical root must appear in the unmasked spectrum.
            for e_ir in ADCFG.e_can:
                self.assertLess(float(np.min(np.abs(e_all - e_ir))), 1e-6)

            pos = 0
            for ir, nr in nroots.items():
                myadc = adc.UADC(mf_sym, ADCFG.frozen, ADCFG.mo_coeff,
                                 mo_energy=ADCFG.mo_energy, f_ov=ADCFG.f_ov).set(
                    verbose=0, method='adc(2)', method_type=mt, wfnsym=ir)
                e_ir, v_ir, _, _ = myadc.kernel(nroots=nr, guess=ADCFG.v_ssfno[:, pos:pos + nr])
                myadc.analyze()
                np.testing.assert_allclose(
                    np.atleast_1d(e_ir) + ADCFG.delta_e[pos:pos + nr],
                    ADCFG.e_can[pos:pos + nr], atol=1e-7)
                mask_ir = myadc._adc_es.get_sym_mask(ir)
                self.assertAlmostEqual(float(np.linalg.norm(v_ir[~mask_ir])), 0.0, places=12)
                pos += nr


if __name__ == "__main__":
    print("FNO/OSFNO calculations for UADC for open-shell OH molecule")
    unittest.main()
