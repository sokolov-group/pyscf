"""Compare the EE matrix action with the serial contraction tables."""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyscf import lib
from pyscf.pbc.adc import kadc_parallel, kadc_rhf_terms as terms
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_rhf_lib import einsum


def make_context(shift, dtype):
    # A cyclic three-point mesh distinguishes +k from -k.
    n, o, v = 3, 2, 3
    rng = np.random.default_rng(17)

    def tensor(labels):
        shape = (n,) * (len(labels) - 1)
        shape += tuple(o if x == 'o' else v for x in labels)
        a = rng.standard_normal(shape)
        if dtype == complex:
            a = a + 1j * rng.standard_normal(shape)
        return a

    k = np.arange(n)
    kc = (k[:, None, None] - k[None, :, None] + k) % n
    r2 = tensor('oovv')
    adc = SimpleNamespace(
        nkpts=n, nocc=o, nvir=v, nmo=o + v, kpts=k, mo_coeff=[r2],
        khelper=SimpleNamespace(kconserv=kc), max_memory=4000,
        nworkers=2, momentum_chunk_size=None, tensor_backend=einsum,
        _parallel_backend=kadc_parallel, verbose=0, stdout=None,
        e_occ=rng.standard_normal((n, o)), e_vir=rng.standard_normal((n, v)),
        t1=[tensor('ov')], t2=[tensor('oovv'), tensor('oovv')],
        doubles_shape=r2.shape,
        _momentum_maps=lambda q: ((k-q) % n, (k+q) % n, (kc-q) % n))
    blocks = {name: tensor(name) for name in _ChemistsERIs.block_names
              if len(name) == 4}
    context = terms.EEContractions(adc, _ChemistsERIs(adc, blocks), shift)
    context.data.update(r1=tensor('ov'), r2=r2)
    return context


class TestEEParallel(unittest.TestCase):
    def test_thread_count_log(self):
        adc = make_context(0, complex).adc
        adc.stdout = io.StringIO()
        adc.verbose = lib.logger.DEBUG
        with lib.with_omp_threads(2):
            for _ in range(3):
                with kadc_parallel.kpoint_mapper(adc, 'ee_doubles', 1):
                    pass
        self.assertEqual(adc.stdout.getvalue().count('ee_doubles threads'), 1)

    def test_davidson(self):
        rng = np.random.default_rng(3)
        adc = make_context(0, complex).adc
        size = 131073
        for dtype in (float, complex):
            a = rng.normal(size=(6, size))
            if dtype == complex:
                a = a + 1j * rng.normal(size=a.shape)
            a /= np.linalg.norm(a, axis=1)[:, None]
            xs = list(a[:4])
            ax = list(a[2:])
            v = a[:4, :2]
            heff = np.zeros((4, 4), dtype=dtype)
            ref = lib.linalg_helper
            with patch.object(kadc_parallel, '_cpu_limit', return_value=2), \
                    kadc_parallel.davidson_ops(adc, size) as ops:
                args = xs, ax, xs[-2:], ax[-2:], np.dot
                h = ops['fill_heff'](heff.copy(), *args)
                np.testing.assert_allclose(
                    h, ref._fill_heff(heff, *args), atol=1e-12)
                np.testing.assert_allclose(
                    ops['gen_x0'](v, xs), ref._gen_x0(v, xs), atol=1e-12)
                def project(fn):
                    trials = [a[4].copy(), None, a[5].copy()]
                    return fn(trials, xs, 1e-14, np.dot)[0]
                np.testing.assert_allclose(
                    project(ops['normalize_xt']), project(ref._normalize_xt_),
                    atol=1e-12)

    def test_doubles(self):
        for dtype in (float, complex):
            for shift in (0, 1):
                with lib.with_omp_threads(2), self.subTest(shift=shift):
                    ctx = make_context(shift, dtype)
                    r2 = ctx.data['r2']
                    add = terms.prepare_ee_doubles(ctx)
                    ctx.adc.nworkers = 1
                    expected = r2.copy()
                    terms.accumulate_ee_terms(
                        ctx, terms.EE_SIGMA_2X['s2'], expected,
                        signs=(1, 1, -1, -1))
                    for workers in (1, 2):
                        ctx.adc.nworkers = workers
                        actual = r2.copy()
                        add(actual, r2)
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-12, atol=1e-11)

    def test_fallback(self):
        ctx = make_context(1, complex)
        ctx.adc.nworkers = 1
        r2 = ctx.data['r2']
        expected = np.zeros_like(r2)
        add = terms.prepare_ee_doubles(ctx)
        add(expected, r2)
        # A later iteration can have less available memory and a new trial.
        with patch.object(kadc_parallel, '_available_bytes', return_value=0):
            actual = np.zeros_like(r2)
            add(actual, -r2)
            np.testing.assert_allclose(actual, -expected, atol=1e-11)

        ctx.adc.momentum_chunk_size = 5
        actual.fill(0)
        terms.prepare_ee_doubles(ctx)(actual, r2)
        np.testing.assert_allclose(actual, expected, atol=1e-11)

    def test_third_order(self):
        ctx = make_context(1, complex)
        ctx.adc.momentum_chunk_size = 7
        n, o, v = ctx.data['r1'].shape
        singles = terms.EE_SINGLES_3['ss']
        cases = [
            ('ID', (n, o, v), (1, -1), terms.EE_SIGMA_3['s1']),
            ('IJCD', ctx.adc.doubles_shape, (1, 1, -1, -1),
             terms.EE_SIGMA_3['s2']),
            ('IDLA', (n, n, o, v, o, v), (1, -1, -1, 1), singles),
            ('IL', (n, o, o), (1, -1), singles),
            ('DA', (n, v, v), (-1, 1), singles),
        ]
        for output, shape, signs, table in cases:
            group = [t for t in table if t[1].endswith('->' + output)]
            self.assertTrue(group)
            with self.subTest(output=output), lib.with_omp_threads(2):
                vectors = []
                for workers in (1, 2):
                    ctx.adc.nworkers = workers
                    out = np.zeros(shape, dtype=complex)
                    terms.accumulate_ee_terms(
                        ctx, group, out, signs=signs, matrix=table is singles)
                    vectors.append(out)
                np.testing.assert_allclose(*vectors, rtol=1e-12, atol=1e-11)


if __name__ == '__main__':
    unittest.main()
