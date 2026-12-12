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
# Author: Samragni Banerjee <samragnibanerjee4@gmail.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

"""Independent EE-ADC(2) sectors with read-only, memory-mapped reference data.

Each worker starts a fresh interpreter for this module. It never imports the
user's main script, inherits an open HDF5 handle, or changes the thread settings
of the parent. Only the parent owns the reference calculation and final results.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import gto
from pyscf.pbc.adc import kadc_solver
from pyscf.pbc.adc.kadc_ee import KRADCEE, _coupling_bytes, _materialize_ovvv
from pyscf.pbc.adc.lib import MomentumContractions


_BLOCKS = ('ovoo', 'oovv', 'ovov', 'ovvo', 'ovvv')
_ORBITALS = ('mo_coeff', 'mo_energy', 'mo_occ', 'kpts')
_THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def worker_count(adc, shifts, nroots, guess):
    """Bound concurrency by PySCF threads, available cores and working sets."""
    limit = adc.nworkers
    if limit is not None and (not isinstance(limit, (int, np.integer)) or limit < 1):
        raise ValueError('nworkers must be a positive integer or None.')
    # Reconstruct only the standard EE driver, never a customized subclass.
    if (type(adc) is not KRADCEE or adc.method != 'adc(2)' or
            adc.frozen is not None or len(shifts) < 2 or limit == 1 or
            any(callable(getattr(KRADCEE, key, None)) for key in vars(adc)) or
            (limit is None and adc.nkpts < 8)):
        return 1
    threads = lib.num_threads()
    if hasattr(os, 'sched_getaffinity'):
        threads = min(threads, len(os.sched_getaffinity(0)))
    count = min(threads, len(shifts), limit or threads)
    if count <= 1:
        return 1

    # Budget both Davidson bases, trial vectors, the singles Hamiltonian,
    # the batched coupling buffers and the Python/SciPy runtime per worker.
    item = np.dtype(adc.t2[0].dtype).itemsize
    vector = item * adc.vector_size()
    space = adc.max_space + 6 * (nroots - 1)
    private = (192_000_000 + _coupling_bytes(adc) + 3 * item * adc.n_singles**2
               + (2*space + 8*nroots + 4) * vector)
    o, v = adc.nocc, adc.nvir
    shared = item * adc.nkpts**3 * (o*v*(o**2 + v**2) + 5*o**2*v**2)
    shared += sum(np.asarray(getattr(adc, key)).nbytes for key in _ORBITALS)
    output = len(shifts) * nroots * (vector + item*adc.nkpts*adc.nmo**2)
    scratch = shared + output + (0 if guess is None else guess.nbytes)
    available = (adc.max_memory - lib.current_memory()[0]) * 1e6
    count = min(count, int((available - shared - 2*output) // private))
    if count < 2 or 2*scratch > shutil.disk_usage(lib.param.TMPDIR).free:
        logger.info(adc, 'Insufficient memory or scratch for concurrent sectors')
        return 1
    logger.debug(adc, 'EE scratch estimate %.1f MB, private memory %.1f MB '
                 'per worker', scratch / 1e6, private / 1e6)
    return int(count)


def _export(folder, adc, eris, guess):
    """Copy only the arrays needed by EE-ADC(2), once per kernel."""
    def save(name, array):
        np.save(folder / name, np.asarray(array), allow_pickle=False)

    for key in _ORBITALS:
        save(key, getattr(adc, key))
    for key in _BLOCKS:
        block = getattr(eris, key)
        if key == 'ovvv' and block is None:
            block = _materialize_ovvv(eris, MomentumContractions(adc, eris))
        save(key, block)
    save('t2_1', adc.t2[0])
    if adc.compute_properties and not adc.approx_trans_moments:
        save('t1_2', adc.t1[0])
        save('t2_2', adc.t2[1])
    if guess is not None:
        save('guess', guess)


def solve(adc, eris, shifts, nroots, guess, workers):
    """Distribute interleaved groups by position, preserving duplicate shifts."""
    env = os.environ.copy()
    env.update(dict.fromkeys(_THREADS, '1'))
    # Support a source checkout added to sys.path by the calling program.
    env['PYTHONPATH'] = os.pathsep.join(map(str, sys.path))
    settings = dict(max_memory=float(adc.max_memory) / workers,
                    conv_tol=float(adc.conv_tol),
                    tol_residual=(None if adc.tol_residual is None
                                  else float(adc.tol_residual)),
                    max_space=int(adc.max_space), max_cycle=int(adc.max_cycle),
                    compute_properties=bool(adc.compute_properties),
                    approx_trans_moments=bool(adc.approx_trans_moments),
                    density_gv=np.asarray(adc.density_gv).tolist(),
                    oscillator_strength_mode=adc.oscillator_strength_mode,
                    verbose=int(adc.verbose))
    results = kadc_solver.allocate_results(adc, len(shifts), nroots)
    with tempfile.TemporaryDirectory(dir=lib.param.TMPDIR) as tmp:
        folder = Path(tmp)
        _export(folder, adc, eris, guess)
        cell = adc.cell.dumps()

        def run_group(rank):
            indices = list(range(rank, len(shifts), workers))
            jobs = [(i, int(shifts[i])) for i in indices]
            request = json.dumps([tmp, cell, settings, jobs, int(nroots)])
            proc = subprocess.run(
                [sys.executable, '-m', 'pyscf.pbc.adc.kadc_parallel'],
                input=request, env=env, text=True, capture_output=True)
            if proc.returncode:
                raise RuntimeError(f'EE worker {rank} failed ({proc.returncode})\n'
                                   + proc.stdout + proc.stderr)
            return indices, proc.stdout + proc.stderr

        # The threads only supervise child processes. No HDF5 is touched here.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for indices, output in pool.map(run_group, range(workers)):
                if output:
                    adc.stdout.write(output)
                for i in indices:
                    with np.load(folder / f'root-{i}.npz') as data:
                        for j, dest in enumerate(results):
                            dest[i] = data[f'arr_{j}']
    return results


def _worker(folder, cell, settings, jobs, nroots):
    """Open shared arrays in this process and use the ordinary serial solver."""
    def load(key):
        return np.asarray(np.load(folder / (key + '.npy'), mmap_mode='r'))

    lib.num_threads(1)
    adc = KRADCEE(gto.Cell.loads(cell), **{k: load(k) for k in _ORBITALS})
    adc.set(**settings)
    adc.density_gv = np.asarray(adc.density_gv)
    full = adc.compute_properties and not adc.approx_trans_moments
    adc.t1 = (load('t1_2') if full else None, None)
    adc.t2 = (load('t2_1'), load('t2_2') if full else None)
    eris = SimpleNamespace(**{k: load(k) for k in _BLOCKS})
    guess = load('guess') if (folder / 'guess.npy').exists() else None
    for i, shift in jobs:
        initial = None if guess is None else guess[i:i+1]
        values = kadc_solver.solve_sectors(adc, eris, [shift], nroots, initial)
        np.savez(folder / f'root-{i}.npz', *(a[0] for a in values))
        del values
        adc._transition_cache.clear()
        adc._ee_momentum.clear()


if __name__ == '__main__':
    path, *args = json.load(sys.stdin)
    _worker(Path(path), *args)
