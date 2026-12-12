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

"""Regression tests for the streaming and batched EE-ADC(2) paths."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pyscf import lib
from pyscf.pbc import adc, gto, scf
from pyscf.pbc.adc import kadc_ee, kadc_parallel


class SectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A nonzero transfer and unequal occupied/virtual dimensions expose
        # transpositions hidden by the two-by-two helium example.
        cell = gto.M(atom='He 0 0 0', a=3*np.eye(3), verbose=0,
                     basis=[[0, (1., 1.)], [0, (.5, 1.)], [0, (.25, 1.)]])
        cls.mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]),
                          exxdiv=None).density_fit().run()

    def test_batched_action(self):
        rng = np.random.default_rng(27)
        model = adc.KRADCEE(self.mf)
        x = rng.normal(size=model.vector_size()) + 1j*rng.normal(size=model.vector_size())
        before = x.copy()
        with model.ao2mo() as eris:
            model.ground_state_energy(eris)
            with patch.object(model, '_doubles_diagonal',
                              wraps=model._doubles_diagonal) as diagonal:
                action, diag = model.gen_matvec(1, eris=eris)
                sigma = action(x)
                np.testing.assert_allclose(action(-x), -sigma, atol=1e-13)
                diagonal.assert_called_once()
            model.max_memory = 0
            self.assertFalse(kadc_ee._fits_couplings(model))
            reference, ref_diag = model.gen_matvec(1, eris=eris)
            np.testing.assert_allclose(sigma, reference(x), rtol=0, atol=1e-12)
            np.testing.assert_allclose(diag, ref_diag, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(before, x)

    def test_second_order_amplitudes(self):
        model = adc.KRADCEE(self.mf)
        model.approx_trans_moments = False
        for backend in ('density_fit', 'incore', 'outcore'):
            with self.subTest(backend=backend), model.ao2mo(backend) as eris:
                model.max_memory = 4000
                model.ground_state_energy(eris)
                doubles = model.t2[1][:]
                ladder = model.imds.t2_1_vvvv[:]
                model.max_memory = 0
                model.ground_state_energy(eris)
                np.testing.assert_allclose(doubles, model.t2[1][:], rtol=0, atol=1e-12)
                np.testing.assert_allclose(ladder, model.imds.t2_1_vvvv[:], rtol=0, atol=1e-12)

    def test_parallel_properties_and_order(self):
        model = adc.KRADCEE(self.mf)
        model.approx_trans_moments = False
        model.nworkers = 1
        order = [2, 0, 2, 1]
        serial = model.kernel(2, kptlist=order)
        flags = model.converged.copy()
        model.nworkers = 2
        env_before = {k: os.getenv(k) for k in kadc_parallel._THREADS}
        with tempfile.TemporaryDirectory() as tmp, patch.object(lib.param, 'TMPDIR', tmp), \
                patch.object(kadc_parallel.lib, 'num_threads', return_value=2), \
                patch.object(os, 'sched_getaffinity', return_value={0, 1}, create=True):
            self.assertEqual(kadc_parallel.worker_count(model, order, 2, None), 2)
            parallel = model.kernel(2, kptlist=order)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            model.compute_properties = False
            energies, _, strengths, transitions = model.kernel(
                2, guess=serial[1], kptlist=order)
            np.testing.assert_allclose(energies, serial[0], atol=1e-7)
            self.assertFalse(strengths.any() or transitions.any())
            self.assertIsNone(model.T)
        self.assertEqual(env_before, {k: os.getenv(k) for k in kadc_parallel._THREADS})
        self.assertEqual(model._kptlist, order)
        np.testing.assert_array_equal(model.converged, flags)
        for expected, actual in zip(serial, parallel):
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)

    def test_worker_limits(self):
        model = adc.KRADCEE(self.mf).run(0)
        order = [0, 1, 2]
        def workers():
            return kadc_parallel.worker_count(model, order, 2, None)

        with patch.object(lib, 'num_threads', return_value=8), \
                patch.object(os, 'sched_getaffinity', return_value={0, 1}, create=True):
            self.assertEqual(workers(), 1)  # Small automatically scheduled job
            model.nworkers = 3
            self.assertEqual(workers(), 2)
            with patch.object(lib, 'num_threads', return_value=1):
                self.assertEqual(workers(), 1)
            model.max_memory = 1
            self.assertEqual(workers(), 1)
            model.nworkers = 0
            with self.assertRaises(ValueError):
                workers()


if __name__ == '__main__':
    unittest.main()
