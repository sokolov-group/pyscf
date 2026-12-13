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

"""Exercise the shared driver without any restricted orbital assumptions."""

import csv
import io
import unittest

import numpy as np

from pyscf.pbc import adc
from pyscf.pbc.adc import kadc_driver
from pyscf.pbc.adc.kadc_momentum import start_sigma


class _TwoBlockModel(adc.KADCBase):
    """Diagonal test problem with unequal spin blocks, no SCF or ERIs."""

    _strength_label = 'Weight'
    max_memory = 64

    def __init__(self):
        self._init_solver_settings('test_kadc_')
        self.kpts = np.zeros((2, 3))
        self.alpha = np.array([1., 3.])
        self.beta = np.array([2.])

    def _prepare_ground_state(self, eris=None):
        self.e_corr = -0.25
        return eris

    def vector_size(self):
        return self.alpha.size + self.beta.size

    @property
    def _result_dtype(self):
        return np.dtype(complex)

    def _transition_shape(self, nroots):
        return (2, nroots)

    def gen_matvec(self, kshift, imds=None, eris=None):
        diagonal = np.concatenate((self.alpha, self.beta)) + kshift
        return lambda vector: diagonal * vector, diagonal

    def get_properties(self, kshift, U, nroots, *, energies):
        weights = np.abs(U)**2
        spin_weights = np.stack([part.sum(axis=0) for part in
                                 np.split(weights, [self.alpha.size])])
        return spin_weights.sum(axis=0), spin_weights


class DriverTests(unittest.TestCase):
    def test_spin_blocks(self):
        """Solve ordered sectors without restricted t2, orbitals or masks."""
        model = _TwoBlockModel()
        sectors = [1, 0, 1]
        guess = np.tile(np.eye(3, dtype=complex)[[0, 2]], (3, 1, 1))
        original = guess.copy()
        energies, roots, strengths, transitions = model.kernel(
            2, guess=guess, kptlist=sectors)
        self.assertTrue(model.converged.all())
        np.testing.assert_allclose(energies, [[2, 3], [1, 2], [2, 3]])
        np.testing.assert_allclose(strengths, 1.)
        np.testing.assert_allclose(transitions, np.tile(np.eye(2), (3, 1, 1)))
        self.assertEqual(roots.dtype, np.dtype(complex))
        np.testing.assert_array_equal(guess, original)
        self.assertEqual(model.kernel(0), -0.25)
        self.assertIsNone(model.U)
        self.assertIsNone(model.X)

    def test_no_restricted_serialization(self):
        """A new spin layout must opt in to worker and checkpoint formats."""
        for option in (dict(nworkers=2), dict(checkpoint_dir='unused')):
            with self.subTest(option=option):
                with self.assertRaisesRegex(NotImplementedError, 'backend'):
                    _TwoBlockModel().set(**option).kernel()

    def test_restricted_adc_types(self):
        """Each ADC type owns its Hamiltonian and transition operators."""
        self.assertIs(adc.KADCBase.kernel, kadc_driver.kernel)
        self.assertIs(adc.KADCBase.get_init_guess, kadc_driver.get_init_guess)
        for cls in (adc.KRADCIP, adc.KRADCEA, adc.KRADCEE):
            self.assertEqual(cls.__bases__, (adc.KRADCBase,))
            self.assertIs(cls.kernel, adc.KADCBase.kernel)
            for name in ('get_imds', 'get_diag', 'matvec', 'get_properties',
                         'get_trans_moments', '_metric_overlap'):
                self.assertIn(name, vars(cls))

    def test_restricted_imports(self):
        """Public drivers bind the numerical routines of their ADC type."""
        from pyscf.pbc.adc import kadc_rhf_ip, kadc_rhf_ea, kadc_rhf_ee

        self.assertIs(adc.KRADCIP, kadc_rhf_ip.KRADCIP)
        self.assertIs(adc.KRADCEA, kadc_rhf_ea.KRADCEA)
        self.assertIs(adc.KRADCEE, kadc_rhf_ee.KRADCEE)
        for cls, module in ((adc.KRADCIP, kadc_rhf_ip),
                            (adc.KRADCEA, kadc_rhf_ea),
                            (adc.KRADCEE, kadc_rhf_ee)):
            for name in ('get_imds', 'get_diag', 'matvec', 'get_properties',
                         'get_trans_moments'):
                self.assertIs(getattr(cls, name), getattr(module, name))

    def test_csv_tables(self):
        """Escape CSV fields, respect verbosity and omit disabled columns."""
        from pyscf.lib import logger
        from pyscf.pbc.adc.kadc_logging import log_table

        model = _TwoBlockModel().set(table_format='csv')
        model.stdout = io.StringIO()
        table = {'k': [0, 1], 'label': ['a, "b" 100%']}
        log_table(model, table)
        self.assertEqual(model.stdout.getvalue(), '')
        model.verbose = logger.INFO
        log_table(model, table)
        rows = list(csv.reader(model.stdout.getvalue().splitlines()))
        self.assertEqual(
            rows, [['k', 'label'], ['0', 'a, "b" 100%'], ['1', '']])
        model.compute_properties = False
        model.kernel(1, kptlist=[1, 0, 1])
        lines = model.stdout.getvalue().splitlines()
        heading = 'Method,k,Root,Energy (Eh),Energy (eV),Converged'
        start = lines.index(heading)
        rows = list(csv.DictReader(lines[start:start + 4]))
        self.assertEqual([row['k'] for row in rows], ['1', '0', '1'])
        with self.assertRaisesRegex(ValueError, 'table_format'):
            model.table_format = 'invalid'

    def test_sigma_views(self):
        """The same singles operation handles orbital and pair axes."""
        trial = np.arange(10.) + 1j
        singles = np.diag([1., 2., 3., 4.])
        for shape in [(4,), (2, 1, 2)]:
            sigma, r1, r2, s1, s2 = start_sigma(
                singles, trial, shape, (2, 3), complex, zero_doubles=True)
            np.testing.assert_array_equal(s1.ravel(), singles @ trial[:4])
            np.testing.assert_array_equal(s2, 0)
            self.assertEqual(r1.shape, shape)
            self.assertEqual(r2.shape, (2, 3))
            for block in (s1, s2):
                self.assertTrue(np.shares_memory(block, sigma))
                self.assertFalse(np.shares_memory(block, trial))
            s2[:] = r2
            np.testing.assert_array_equal(sigma[4:], trial[4:])


if __name__ == '__main__':
    unittest.main()
