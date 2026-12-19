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
# Author: Samragni Banerjee <samragnibanerjee4@gmail.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#
import os
import unittest
from unittest import mock

import numpy as np

from pyscf.pbc import adc, gto, scf
from pyscf.pbc.adc import kadc_parallel as backend


def setUpModule():
    global cell, kpts, kadc
    cell = gto.M(
        unit='B',
        a=[[0., 3.37013733, 3.37013733],
           [3.37013733, 0., 3.37013733],
           [3.37013733, 3.37013733, 0.]],
        mesh=[13] * 3,
        atom='''He 0 0 0
                  He 1.68506866 1.68506866 1.68506866''',
        basis='gth-dzv',
        pseudo='gth-pade',
        verbose=0,
    )

    nmp = [1, 1, 2]

    # periodic calculation at gamma point
    kpts = cell.make_kpts(nmp)
    kpts -= kpts[0]
    kmf = scf.KRHF(cell, kpts, exxdiv=None).density_fit().run()
    kadc = adc.KRADCIP(kmf)


def tearDownModule():
    global cell, kadc
    del cell, kadc


class KnownValues(unittest.TestCase):

    def test_auto_memory(self):
        mf = mock.Mock(max_memory=4000)
        ram = mock.patch.object(backend.lib.misc, 'available_memory',
                                return_value=10e9)
        rss = mock.patch.object(backend.lib, 'current_memory',
                                return_value=(150, 0))
        with mock.patch.dict(os.environ), ram, rss:
            os.environ.pop('PYSCF_MAX_MEMORY', None)
            self.assertEqual(backend.default_memory(mf), 8150)
            mf.max_memory = 2000
            self.assertEqual(backend.default_memory(mf), 2000)
            mf.max_memory = 4000
            os.environ['PYSCF_MAX_MEMORY'] = '4000'
            self.assertEqual(backend.default_memory(mf), 4000)

    def test_sector_worker_limits(self):
        model = adc.KRADCIP(kadc._scf)
        model.t2 = (0j, None)  # Only the dtype is needed for scheduling.

        def count():
            return backend.worker_count(model, [0, 1], 1, arrays={})

        threads = mock.patch.object(backend.lib, 'num_threads', return_value=4)
        affinity = mock.patch.object(os, 'sched_getaffinity', create=True,
                                     return_value={0, 1})
        memory = mock.patch.object(backend, '_available_bytes',
                                   return_value=4e9)
        with threads, affinity, memory as ram:
            self.assertEqual(count(), 2)
            model.nworkers = 1
            self.assertEqual(count(), 1)
            model.nworkers = None
            ram.return_value = 250e6
            self.assertEqual(count(), 1)

    def test_parallel_adc3(self):
        model = adc.KRADCIP(kadc._scf)
        model.method = 'adc(3)'
        model.approx_trans_moments = False
        model.nworkers = 1
        eris = model.ao2mo()
        e, _, p, _ = model.kernel(nroots=2, eris=eris)
        singles = model.t1[1].copy()
        model.nworkers = None
        cpus = mock.patch.object(backend, '_cpu_limit', return_value=2)
        solver = mock.patch.object(backend, 'solve', wraps=backend.solve)
        with cpus, solver as launch:
            ep, _, pp, _ = model.kernel(nroots=2, eris=eris)
        # First build T1(3), then solve for the two requested roots.
        singles_job, sector_job = launch.call_args_list
        self.assertEqual(singles_job.kwargs['nroots'], 0)
        self.assertEqual(sector_job.kwargs['nroots'], 2)
        np.testing.assert_allclose(ep, e, atol=1e-8)
        np.testing.assert_allclose(pp, p, atol=1e-7)
        np.testing.assert_allclose(model.t1[1], singles, atol=1e-10)

    def test_ip_adc2_k(self):
        e, _, p, _ = kadc.kernel(nroots=3, kptlist=[0])

        self.assertAlmostEqual(e[0][0], 0.03211224, 4)
        self.assertAlmostEqual(e[0][1], 0.52088413, 4)
        self.assertAlmostEqual(e[0][2], 0.92916398, 4)

        self.assertAlmostEqual(p[0][0], 1.89132918, 4)
        self.assertAlmostEqual(p[0][1], 1.80157487, 4)
        self.assertAlmostEqual(p[0][2], 0.00004972, 4)

    def test_ip_adc2x_k_high_cost(self):
        nmp = [2, 2, 2]
        kpts = cell.make_kpts(nmp)
        kpts -= kpts[0]
        kmf = scf.KRHF(cell, kpts, exxdiv=None).density_fit().run()
        kadc = adc.KRADCIP(kmf)
        kadc.method = 'adc(2)-x'
        e, _, p, _ = kadc.kernel(nroots=3, kptlist=[0])

        self.assertAlmostEqual(e[0][0], 0.13741437, 4)
        self.assertAlmostEqual(e[0][1], 0.65279043, 4)
        self.assertAlmostEqual(e[0][2], 1.08236251, 4)

        self.assertAlmostEqual(p[0][0], 1.93375487, 4)
        self.assertAlmostEqual(p[0][1], 1.90733872, 4)
        self.assertAlmostEqual(p[0][2], 0.00357151, 4)

    def test_ip_adc3_k(self):
        kmf = scf.KRHF(cell, kpts, exxdiv=None).run()
        kadc = adc.KRADCIP(kmf)
        kadc.method = 'adc(3)'
        e, _, p, _ = kadc.kernel(nroots=3, kptlist=[0])

        self.assertAlmostEqual(e[0][0], 0.03297725, 4)
        self.assertAlmostEqual(e[0][1], 0.52724032, 4)
        self.assertAlmostEqual(e[0][2], 0.85718537, 4)

        self.assertAlmostEqual(p[0][0], 1.90849228, 4)
        self.assertAlmostEqual(p[0][1], 1.80306363, 4)
        self.assertAlmostEqual(p[0][2], 0.00578080, 4)


if __name__ == "__main__":
    print("k-point calculations for IP-ADC methods")
    unittest.main()
