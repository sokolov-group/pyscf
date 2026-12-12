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

"""Orbital-phase regression tests for charged periodic ADC."""

import unittest

import numpy as np

from pyscf.pbc import adc, gto, scf


def _reference(symbol, nkpts):
    """Use the two-site lattice from Qiming Sun's IP phase example."""
    cell = gto.M(
        unit='B',
        a=[[0., 3.37013733, 3.37013733],
           [3.37013733, 0., 3.37013733],
           [3.37013733, 3.37013733, 0.]],
        atom=f'{symbol} 0 0 0; {symbol} 1.68506866 1.68506866 1.68506866',
        basis='gth-dzv', pseudo='gth-pade', verbose=0)
    mesh = cell.make_kpts([1, 1, nkpts])
    return scf.KRHF(cell, mesh, exxdiv=None).density_fit().run()


def _configuration_phases(model, phase, shift):
    """Return orbital and configuration phases for the packed action.

    Each particle carries its orbital phase, each hole the conjugate.
    The second momentum of the exchange pair follows from conservation.
    """
    occupied = phase[:, :model.nocc]
    virtual = phase[:, model.nocc:]
    first, second = np.indices((model.nkpts, model.nkpts))
    partner = model.khelper.kconserv[shift, second, first]
    if isinstance(model, adc.KRADCIP):
        orbital = phase[shift].conj()
        singles = occupied[shift].conj()
        doubles = np.einsum('...a,...j,...k->...ajk', virtual[first],
                            occupied[second].conj(), occupied[partner].conj())
    else:
        orbital = phase[shift]
        singles = virtual[shift]
        doubles = np.einsum('...i,...a,...b->...iab', occupied[first].conj(),
                            virtual[second], virtual[partner])
    return orbital, np.concatenate((singles, doubles.ravel()))


class ChargedPhases(unittest.TestCase):
    def test_hydrogen_poles(self):
        """Rephase each MO, then independently rephase every k-point MO."""
        mf = _reference('H', 2)
        coeff = np.asarray(mf.mo_coeff)
        rng = np.random.default_rng(17)
        phases = (np.ones((2, mf.cell.nao)),
                  np.tile(np.exp(5j * rng.random(mf.cell.nao)), (2, 1)),
                  np.exp(5j * rng.random((2, mf.cell.nao))))
        for cls in (adc.KRADCIP, adc.KRADCEA):
            for method in ('adc(2)', 'adc(2)-x', 'adc(3)'):
                with self.subTest(cls=cls.__name__, method=method):
                    for index, phase in enumerate(phases):
                        model = cls(mf, mo_coeff=coeff * phase[:, None, :])
                        model.set(method=method, conv_tol=1e-9,
                                  tol_residual=1e-6, max_space=24)
                        e, u, p, x = model.kernel(nroots=3, kptlist=[0])
                        self.assertTrue(model.converged.all())
                        if index == 0:
                            energies, strengths = e.copy(), p.copy()
                        np.testing.assert_allclose(e, energies, atol=1e-8)
                        np.testing.assert_allclose(p, strengths, atol=1e-8)
                        np.testing.assert_allclose(
                            x[0], model.get_trans_moments(0) @ u[0].T,
                            atol=1e-11)
                        if cls is adc.KRADCIP and method == 'adc(2)':
                            np.testing.assert_allclose(
                                e[0], [0.23287372, 0.43708345, 0.43708345],
                                atol=1e-7)
                            self.assertGreater(p[0, 1], p[0, 2])
                            self.assertAlmostEqual(
                                p[0, 1:].sum(), 0.00931742, 6)
                            gram = [[model._metric_overlap(0, a, b)
                                     for b in u[0, 1:]] for a in u[0, 1:]]
                            np.testing.assert_allclose(
                                gram, np.eye(2), atol=1e-10)

    def test_nonzero_sector(self):
        """Check both matrix and transition actions on complex Bloch MOs."""
        mf = _reference('He', 3)
        coeff = np.asarray(mf.mo_coeff)
        rng = np.random.default_rng(291)
        phase = np.exp(5j * rng.random((3, mf.cell.nao)))
        shift = 1
        for cls in (adc.KRADCIP, adc.KRADCEA):
            base = cls(mf)
            rotated = cls(mf, mo_coeff=coeff * phase[:, None, :])
            for model in (base, rotated):
                model.set(method='adc(3)', chunk_size=1)
            with base.ao2mo() as eris, rotated.ao2mo() as other:
                base.ground_state_energy(eris)
                rotated.ground_state_energy(other)
                orbital, config = _configuration_phases(base, phase, shift)
                trial = (rng.normal(size=config.size)
                         + 1j * rng.normal(size=config.size))
                for method in ('adc(2)', 'adc(2)-x', 'adc(3)'):
                    with self.subTest(cls=cls.__name__, method=method):
                        base.method = rotated.method = method
                        for model in (base, rotated):
                            model.approx_trans_moments = method == 'adc(3)'
                        action, diag = base.gen_matvec(shift, eris=eris)
                        changed, d = rotated.gen_matvec(shift, eris=other)
                        np.testing.assert_allclose(d, diag, atol=1e-11)
                        np.testing.assert_allclose(
                            changed(config * trial), config * action(trial),
                            atol=1e-11, rtol=1e-11)
                        np.testing.assert_allclose(
                            rotated.get_trans_moments(shift) * config,
                            orbital[:, None] * base.get_trans_moments(shift),
                            atol=1e-11, rtol=1e-11)


if __name__ == '__main__':
    unittest.main()
