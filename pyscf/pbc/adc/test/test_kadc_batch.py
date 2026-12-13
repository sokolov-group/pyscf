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

"""Independent checks of batched and streamed periodic ADC contractions."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from pyscf.pbc import adc, gto, scf
from pyscf.pbc.adc.kadc_momentum import MomentumContractions


class BatchTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Unequal orbital dimensions and a complex transfer expose swaps
        # and misplaced conjugations hidden by a Gamma-only calculation.
        cell = gto.M(atom='He 0 0 0; He 0 0 1.7', a=4 * np.eye(3),
                     basis=[[0, (1., 1.)], [0, (.5, 1.)], [0, (.25, 1.)]],
                     verbose=0)
        cls.mf = scf.KRHF(cell, cell.make_kpts([1, 1, 3]),
                          exxdiv=None).density_fit().run()

    def _model(self, cls):
        model = cls(self.mf, frozen=[5])
        model.method = 'adc(3)'
        model.approx_trans_moments = False
        model.momentum_chunk_size = 7
        return model

    def test_charged_actions(self):
        rng = np.random.default_rng(724)
        for cls in (adc.KRADCIP, adc.KRADCEA):
            for storage in ('density_fit', 'incore', 'outcore'):
                model = self._model(cls)
                with model.ao2mo(storage) as eris:
                    model.ground_state_energy(eris)
                    size = model.vector_size()
                    x = rng.normal(size=size) + 1j * rng.normal(size=size)
                    original = x.copy()
                    # ADC(3) amplitudes also include the lower orders.
                    for order in ('adc(2)', 'adc(2)-x', 'adc(3)'):
                        with self.subTest(cls=cls, eri=storage, order=order):
                            model.max_memory = 4000
                            model.method = order
                            m = model.get_imds(eris)
                            fast = model.matvec(1, m, eris)
                            expected = fast(x)
                            model.max_memory = 0
                            model.chunk_size = 1
                            stream = model.matvec(1, m, eris)
                            kernels = model._stream
                            with patch.object(
                                    kernels, 'apply_adc2_terms',
                                    wraps=kernels.apply_adc2_terms) as base:
                                actual = stream(x)
                                base.assert_called_once()
                            np.testing.assert_allclose(
                                actual, expected, atol=2e-12, rtol=0)
                            np.testing.assert_allclose(
                                fast(1j * x), 1j * expected,
                                atol=2e-12, rtol=0)
                            np.testing.assert_array_equal(x, original)

    def test_state_specific_density(self):
        """Check the reference contribution to the ADC(2) FNO block."""
        for cls in (adc.KRADCIP, adc.KRADCEA):
            model = self._model(cls).set(method='adc(2)')
            with self.subTest(cls=cls):
                model.kernel(1, kptlist=[1])
                ket = model.U[0, 0].copy()
                original = ket.copy()
                density = model.make_rdm1_eigenvectors
                difference = (density(ket, ket, 1, True)
                              - density(ket, ket, 1, False))
                reference = model.make_ref_rdm1(with_frozen=False)
                # if_ss adds the correlation correction and one occupied
                # identity. The spin-summed reference has two identities.
                occupied = slice(model.nocc)
                expected = reference.copy()
                expected[:, occupied, occupied] -= np.eye(model.nocc)
                np.testing.assert_allclose(
                    difference, expected, atol=2e-12, rtol=0)
                np.testing.assert_array_equal(ket, original)

    def test_third_order_singles(self):
        model = self._model(adc.KRADCEE)
        with model.ao2mo() as eris:
            model.ground_state_energy(eris)
            for shift in (0, 1):
                model.max_memory = 4000
                result = model._get_adc1_ham(eris, shift)
                initial = result.copy()
                model._get_adc3_ham(eris, shift, M=result)
                model.max_memory = 0
                reference = model._get_adc3_ham(eris, shift)
                np.testing.assert_allclose(
                    result, initial + reference, atol=2e-12, rtol=0)

    def test_cache_budget(self):
        """A zero budget must bypass the caches without changing results."""
        model = self._model(adc.KRADCIP)
        with model.ao2mo() as eris:
            model.ground_state_energy(eris)
            context = MomentumContractions(model, eris, cache_bytes=0)
            term = (1., 'I->I', ('eo',))
            energy = context.contract(term, {'I': 1}, (0,))
            np.testing.assert_array_equal(energy, model.e_occ[1])
            # Inconsistent momenta produce an empty, zero-cost plan.
            # A disabled cache must skip that case too.
            values = context.contract(
                (1., 'Ia->Ia', ('t1_2',)), {'I': 0, 'a': 1}, (1, -1))
            self.assertIsNone(values)
            self.assertFalse(context._cache)
            self.assertFalse(context._plans)
            with self.assertRaises(ValueError):
                MomentumContractions(model, eris, cache_bytes=-1)

    def test_invalid_backend(self):
        model = self._model(adc.KRADCIP)
        with self.assertRaisesRegex(ValueError, 'tensor_backend'):
            model.tensor_backend = 'unknown'

    @unittest.skipUnless(find_spec('opt_einsum'), 'requires opt_einsum')
    def test_alternate_backend(self):
        rng = np.random.default_rng(425)
        for cls in (adc.KRADCIP, adc.KRADCEA, adc.KRADCEE):
            model = self._model(cls)
            model.momentum_chunk_size = None
            size = model.vector_size()
            x = rng.normal(size=size) + 1j * rng.normal(size=size)
            with self.subTest(cls=cls), model.ao2mo() as eris:
                model.ground_state_energy(eris)
                base, diag = model.gen_matvec(1, eris=eris)
                expected = base(x)
                model.tensor_backend = 'opt_einsum'
                other, new_diag = model.gen_matvec(1, eris=eris)
                np.testing.assert_allclose(new_diag, diag, atol=2e-12, rtol=0)
                np.testing.assert_allclose(
                    other(x), expected, atol=2e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
