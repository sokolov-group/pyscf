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
import unittest

from pyscf import adc as mol_adc
from pyscf.pbc import adc, gto, scf
from pyscf.pbc.tools.pbc import super_cell


def setUpModule():
    global cell, myadc, kadc
    cell = gto.Cell()
    cell.build(
        a='''
            0.000000     1.783500     1.783500
            1.783500     0.000000     1.783500
            1.783500     1.783500     0.000000
        ''',
        atom='C 1.337625 1.337625 1.337625; C 2.229375 2.229375 2.229375',
        verbose=5,
        output='/dev/null',
        basis='gth-dzv',
        pseudo='gth-pade',
    )

    nmp = [1, 1, 3]

    # treating supercell at gamma point
    supcell = super_cell(cell, nmp)
    mf = scf.RHF(supcell, exxdiv=None).density_fit()
    mf.kernel()
    myadc = mol_adc.RADC(mf)
    myadc.approx_trans_moments = True

    # periodic calculation at gamma point
    kpts = cell.make_kpts(nmp)
    kpts -= kpts[0]
    kmf = scf.KRHF(cell, kpts, exxdiv=None).density_fit().run()
    kadc = adc.KRADCIP(kmf)


def tearDownModule():
    global cell, myadc, kadc
    cell.stdout.close()
    del cell, myadc, kadc


class KnownValues(unittest.TestCase):

    def test_ip_adc2_supercell_vs_k_high_cost(self):
        e1, _, p1, _ = myadc.kernel(nroots=3)
        e2, _, p2, _ = kadc.kernel(nroots=3, kptlist=[0])

        ediff = e1[0] - e2[0][0]
        pdiff = p1[0] - p2[0][0]

        self.assertAlmostEqual(ediff, 0.00000000, 2)
        self.assertAlmostEqual(pdiff, 0.00000000, 2)

    def test_ip_adc2x_supercell_vs_k_high_cost(self):
        myadc.method = 'adc(2)-x'
        e1, _, p1, _ = myadc.kernel(nroots=3)

        kadc.method = 'adc(2)-x'
        e2, _, p2, _ = kadc.kernel(nroots=3, kptlist=[0])

        ediff = e1[0] - e2[0][0]
        pdiff = p1[0] - p2[0][0]

        self.assertAlmostEqual(ediff, 0.00000000, 2)
        self.assertAlmostEqual(pdiff, 0.00000000, 2)

    def test_ip_adc3_supercell_vs_k_high_cost(self):
        myadc.method = 'adc(3)'
        e1, _, p1, _ = myadc.kernel(nroots=3)

        kadc.method = 'adc(3)'
        e2, _, p2, _ = kadc.kernel(nroots=3, kptlist=[0])

        ediff = e1[0] - e2[0][0]
        pdiff = p1[0] - p2[0][0]

        self.assertAlmostEqual(ediff, 0.00000000, 2)
        self.assertAlmostEqual(pdiff, 0.00000000, 2)


if __name__ == "__main__":
    print("supercell vs k-point calculations for IP-ADC methods")
    unittest.main()
