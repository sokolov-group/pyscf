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

"""Regression tests for periodic ADC batching and sector scheduling."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pyscf import lib
from pyscf.pbc import adc, gto, scf
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc import kadc_parallel, kadc_rhf_ee, kadc_driver


@contextmanager
def two_cpus():
    """Exercise real subprocesses even on a one-thread test runner."""
    with patch.object(lib, 'num_threads', return_value=2), \
            patch.object(os, 'sched_getaffinity', create=True,
                         return_value={0, 1}):
        yield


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
        size = model.vector_size()
        x = rng.normal(size=size) + 1j * rng.normal(size=size)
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
            self.assertLessEqual(kadc_rhf_ee._coupling_chunk(model), 0)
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
                singles = model.t1[0].copy()
                first = model.t2[0][:]
                doubles = model.t2[1][:]
                ladder = model.imds.t2_1_vvvv[:]
                model.max_memory = 0
                model.ground_state_energy(eris)
                fast = singles, first, doubles, ladder
                slow = (model.t1[0], *model.t2, model.imds.t2_1_vvvv)
                for actual, expected in zip(fast, slow):
                    np.testing.assert_allclose(
                        actual, expected[:], rtol=0, atol=1e-12)

    def test_parallel_properties_and_order(self):
        model = adc.KRADCEE(self.mf)
        model.approx_trans_moments = False
        model.nworkers = 1
        order = [2, 0, 2, 1]
        serial = model.kernel(2, kptlist=order)
        flags = model.converged.copy()
        model.nworkers = 2
        env_before = {k: os.getenv(k) for k in kadc_parallel._THREADS}
        with tempfile.TemporaryDirectory() as tmp, two_cpus(), \
                patch.object(lib.param, 'TMPDIR', tmp):
            count = kadc_parallel.worker_count(model, order, 2, None)
            self.assertEqual(count, 2)
            parallel = model.kernel(2, kptlist=order)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            model.compute_properties = False
            energies, _, strengths, transitions = model.kernel(
                2, guess=serial[1], kptlist=order)
            np.testing.assert_allclose(energies, serial[0], atol=1e-7)
            self.assertFalse(strengths.any() or transitions.any())
            self.assertIsNone(model.T)
        env_after = {k: os.getenv(k) for k in kadc_parallel._THREADS}
        self.assertEqual(env_before, env_after)
        self.assertEqual(model._kptlist, order)
        np.testing.assert_array_equal(model.converged, flags)
        for expected, actual in zip(serial, parallel):
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)

    def test_worker_inputs(self):
        """Share only sector-specific blocks, intermediates and options."""
        for cls, expected in (
                (adc.KRADCIP, {'ovoo'}),
                (adc.KRADCEA, {'ovvv', 'Lov', 'Lvv'}),
                (adc.KRADCEE, {'ovoo', 'ovvv', 'Lov', 'Lvv', 'ovvo', 'oovv',
                               'ovov'})):
            with self.subTest(cls=cls.__name__):
                solver = cls(self.mf)
                options = kadc_parallel.settings(solver)
                for key in ('oscillator_strength_mode', 'density_gv'):
                    self.assertEqual(key in options, cls is adc.KRADCEE)
                reference = dict.fromkeys(_ChemistsERIs.block_names)
                arrays = kadc_parallel.worker_arrays(solver, reference, None)
                self.assertEqual(set(arrays), expected)

    def test_periodic_worker_properties(self):
        """Optical settings must survive a round trip to EE workers."""
        model = adc.KRADCEE(self.mf).set(oscillator_strength_mode='periodic')
        model.density_gv = model.cell.reciprocal_vectors()[0]
        model.nworkers = 1
        expected = model.kernel(1, kptlist=[1, 0])[2]
        model.nworkers = 2
        with two_cpus(), patch.object(
                kadc_parallel, 'solve', wraps=kadc_parallel.solve) as solve:
            actual = model.kernel(1, kptlist=[1, 0])[2]
            solve.assert_called_once()
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)

    def test_all_sector_drivers(self):
        """Compare all sector/order combinations on a nonzero transfer."""
        order = [1, 0]
        for cls in (adc.KRADCIP, adc.KRADCEA, adc.KRADCEE):
            for method in ('adc(2)', 'adc(2)-x', 'adc(3)'):
                with self.subTest(cls=cls.__name__, method=method), two_cpus():
                    model = cls(self.mf)
                    model.method = method
                    model.approx_trans_moments = False
                    model.nworkers = 1
                    serial = model.kernel(1, kptlist=order)
                    flags = model.converged.copy()
                    model.nworkers = 2
                    with patch.object(kadc_parallel, 'solve',
                                      wraps=kadc_parallel.solve) as run:
                        parallel = model.kernel(1, kptlist=order)
                        run.assert_called_once()
                    np.testing.assert_array_equal(flags, model.converged)
                    for x, y in zip(serial, parallel):
                        np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)

    def test_fno_sectors(self):
        for cls in (adc.KRADCIPFNO, adc.KRADCEAFNO, adc.KRADCEEFNO):
            with self.subTest(cls=cls.__name__), two_cpus():
                serial = cls(self.mf).set(nworkers=1)
                serial.kernel(1, nvir_act=1, kptlist=[1, 0])
                parallel = cls(self.mf).set(nworkers=2)
                with patch.object(kadc_parallel, 'solve',
                                  wraps=kadc_parallel.solve) as run:
                    parallel.kernel(1, nvir_act=1, kptlist=[1, 0])
                    self.assertEqual(run.call_count, 2)
                np.testing.assert_allclose(
                    serial.e_ssfno, parallel.e_ssfno, atol=1e-10, rtol=0)

    def test_bounded_higher_orders(self):
        """Compare complex batched actions and densities to scalar sums."""
        model = adc.KRADCEE(self.mf)
        model.method = 'adc(3)'
        model.approx_trans_moments = False
        model.momentum_chunk_size = 7
        rng = np.random.default_rng(15)
        size = model.vector_size()
        x = rng.normal(size=size) + 1j * rng.normal(size=size)
        with model.ao2mo() as eris:
            model.ground_state_energy(eris)
            matrix = model.get_imds(eris, kshift=1)
            fast = model.matvec(1, matrix, eris)(x)
            density = model.get_trans_moments(1, x[:, None])
            model.max_memory = 0
            slow = model.matvec(1, matrix, eris)(x)
            reference = model.get_trans_moments(1, x[:, None])
            np.testing.assert_allclose(fast, slow, atol=1e-12, rtol=0)
            np.testing.assert_allclose(density, reference, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            model.momentum_chunk_size = 0

    def test_restart(self):
        model = adc.KRADCEE(self.mf)
        order = [2, 0, 1]
        with tempfile.TemporaryDirectory() as tmp, model.ao2mo() as eris:
            model.checkpoint_dir = tmp
            model.nworkers = 2
            with two_cpus():
                full = model.kernel(1, kptlist=order, eris=eris)
            files = list(Path(tmp).glob('*/*.npz'))
            self.assertEqual(len(files), len(order))
            files[0].write_bytes(b'incomplete')
            model.nworkers = 1
            with patch.object(kadc_driver, 'solve_kpoint',
                              wraps=kadc_driver.solve_kpoint) as solve:
                resumed = model.kernel(1, kptlist=order, eris=eris)
                solve.assert_called_once()
                for x, y in zip(full, resumed):
                    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)
                solve.reset_mock()
                model.kernel(1, kptlist=order, eris=eris)
                solve.assert_not_called()
                model.compute_properties = False
                model.kernel(1, kptlist=order, eris=eris)
                self.assertEqual(solve.call_count, len(order))

    def test_representatives(self):
        model = adc.KRADCEE(self.mf)
        representatives, indices, weights = model.irreducible_sectors()
        self.assertEqual(len(representatives), 2)
        self.assertAlmostEqual(weights.sum(), 1)
        full = model.kernel(1)[0]
        reduced = model.kernel(1, kptlist=representatives)[0]
        np.testing.assert_allclose(full, reduced[indices], atol=1e-8)

    def test_worker_limits(self):
        model = adc.KRADCEE(self.mf).run(0)
        order = [0, 1, 2]

        def workers():
            return kadc_parallel.worker_count(model, order, 2, None)

        with patch.object(lib, 'num_threads', return_value=8), \
                patch.object(os, 'sched_getaffinity', create=True,
                             return_value={0, 1}):
            self.assertEqual(workers(), 1)  # Small automatically scheduled job
            model.method = 'adc(3)'
            self.assertEqual(workers(), 2)
            model.method = 'adc(2)'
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
