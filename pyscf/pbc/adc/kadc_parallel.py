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

"""Parallel reference contractions and momentum sectors for periodic ADC.

Threads share the batched NumPy operands. For third-order singles and
Davidson solves, start fresh interpreters to avoid inheriting HDF5 handles
or importing the user's input script. Each process reads memory-mapped
arrays and claims one k point at a time.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import gto
from pyscf.pbc.adc import kadc_amplitudes, kadc_driver
from pyscf.pbc.adc.kadc_ao2mo import _ChemistsERIs
from pyscf.pbc.adc.kadc_momentum import MomentumContractions
from pyscf.pbc.adc.kadc_rhf_lib import einsum

_ORBITALS = ('mo_coeff', 'mo_energy', 'mo_occ')
_THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'NUMEXPR_NUM_THREADS')


def _worker_class(name):
    """Rebuild only public restricted ADC drivers in a worker."""
    from pyscf.pbc import adc
    cls = vars(adc).get(name)
    if isinstance(cls, type) and issubclass(cls, adc.KRADCBase):
        return cls
    return None


def _tensor_backend_ref(adc):
    """Identify the default or a module-level callable for fresh workers."""
    backend = adc.tensor_backend
    if backend is einsum:
        return ()
    module = getattr(backend, '__module__', None)
    name = getattr(backend, '__name__', None)
    owner = sys.modules.get(module)
    if (module != '__main__' and getattr(owner, '__spec__', None) is not None
            and name is not None and getattr(owner, name, None) is backend):
        return module, name
    return None


def _free_memory():
    """Available RAM in bytes, including a Linux cgroup v2 limit if present."""
    try:
        with open('/proc/meminfo') as info:
            free = next(int(line.split()[1]) * 1024 for line in info
                        if line.startswith('MemAvailable:'))
    except (OSError, StopIteration):
        try:
            return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (AttributeError, OSError, ValueError):
            return None
    group = Path('/sys/fs/cgroup')
    try:
        limit = int((group / 'memory.max').read_text())
        used = int((group / 'memory.current').read_text())
        free = min(free, max(0, limit - used))
    except (OSError, ValueError):  # No limit or memory.max is "max".
        pass
    return free


def default_memory(mf):
    """Return the ADC memory budget in MB, reserving 20% of free RAM."""
    # PySCF uses 4000 MB when no budget was configured.
    if mf.max_memory != 4000 or 'PYSCF_MAX_MEMORY' in os.environ:
        return mf.max_memory
    free = _free_memory()
    if free is None:
        return mf.max_memory
    return int(lib.current_memory()[0] + 0.8 * free / 1e6)


def _available_bytes(adc):
    """Return the smaller of the remaining PySCF budget and available RAM."""
    mem_avail = (adc.max_memory - lib.current_memory()[0]) * 1e6
    free = _free_memory()
    if free is not None:
        mem_avail = min(mem_avail, free)
    return mem_avail


def _cpu_limit(adc, njobs):
    """Limit concurrency to the CPUs and PySCF threads assigned to this job."""
    nworkers = adc.nworkers
    if nworkers is not None and (
            not isinstance(nworkers, (int, np.integer)) or nworkers < 1):
        raise ValueError('nworkers must be a positive integer or None.')
    if hasattr(os, 'sched_getaffinity'):
        ncpu = len(os.sched_getaffinity(0))
    else:
        ncpu = os.cpu_count() or 1
    return max(1, min(ncpu, lib.num_threads(), njobs, nworkers or ncpu))


def map_kpoints(adc, function, workspace):
    """Apply function(ki) in mesh order. Workspace is in bytes per thread."""
    with kpoint_mapper(adc, function.__name__, workspace) as run:
        return run(function)


@contextmanager
def kpoint_mapper(adc, name, workspace):
    """Reuse a thread pool for successive sweeps over k points."""
    nkpts = adc.nkpts
    mem_avail = _available_bytes(adc)
    nfit = int(mem_avail // max(workspace, 1))
    nthreads = min(_cpu_limit(adc, nkpts), max(1, nfit))
    counts = adc.__dict__.setdefault('_thread_counts', {})
    if counts.get(name) != nthreads:
        logger.debug(adc, 'ADC %s threads = %d', name, nthreads)
        counts[name] = nthreads
    if nthreads == 1:
        yield lambda function: [function(ki) for ki in range(nkpts)]
        return

    # Avoid nested OpenMP teams inside each k-point contraction.
    with ThreadPoolExecutor(max_workers=nthreads, initializer=lib.num_threads,
                            initargs=(1,)) as pool:
        yield lambda function: list(pool.map(function, range(nkpts)))


@contextmanager
def davidson_ops(adc, size):
    """Parallel subspace operations for large in-memory ADC vectors."""
    threads = _cpu_limit(adc, max(1, size // 65536))
    if threads == 1:
        yield {}
        return

    logger.debug(adc, 'ADC Davidson threads = %d', threads)
    with ThreadPoolExecutor(max_workers=threads, initializer=lib.num_threads,
                            initargs=(1,)) as pool:
        def fill_heff(heff, xs, ax, xt, axt, dot):
            if type(xs) is not list:  # Keep HDF5 access sequential.
                return lib.linalg_helper._fill_heff(heff, xs, ax, xt, axt, dot)
            start = len(xs) - len(xt)

            def fill(i):
                for j in range(start, len(xs)):
                    heff[i, j] = np.vdot(xs[i], ax[j])
                    if i < start:
                        heff[j, i] = np.vdot(xs[j], ax[i])

            list(pool.map(fill, range(len(xs))))
            return heff

        def gen_x0(v, xs):
            if type(xs) is not list:
                return lib.linalg_helper._gen_x0(v, xs)
            # Keep the root slices in cache while streaming through the basis.
            space, roots = v.shape
            out = np.zeros((roots, size), dtype=np.result_type(v, xs[0]))

            def build(bounds):
                lo, hi = bounds
                buf = np.empty(hi - lo, dtype=out.dtype)
                for i in reversed(range(space)):
                    x = xs[i][lo:hi]
                    for j in range(roots):
                        np.multiply(x, v[i, j], out=buf)
                        out[j, lo:hi] += buf

            list(pool.map(build, lib.prange(0, size, 32768)))
            return out

        def normalize_xt(xt, xs, threshold, dot):
            if type(xs) is not list:
                return lib.linalg_helper._normalize_xt_(xt, xs, threshold, dot)

            # Keep modified Gram-Schmidt order. Split each dot product and
            # update across disjoint slices, even for a single remaining root.
            trials = [x for x in xt if x is not None]
            chunks = list(lib.prange(0, size, (size + threads - 1) // threads))

            def overlaps(bounds):
                lo, hi = bounds
                return [np.vdot(basis[lo:hi], x[lo:hi]) for x in trials]

            def subtract(bounds):
                lo, hi = bounds
                for x, weight in zip(trials, weights):
                    x[lo:hi] -= basis[lo:hi] * weight

            for basis in xs:
                weights = np.sum(list(pool.map(overlaps, chunks)), axis=0)
                list(pool.map(subtract, chunks))
            return lib.linalg_helper._normalize_xt_(trials, [], threshold, dot)

        yield dict(fill_heff=fill_heff, gen_x0=gen_x0,
                   normalize_xt=normalize_xt)


def worker_count(adc, jobs, nroots, arrays):
    """Estimate the number of concurrent Davidson solves for pending jobs."""
    itemsize = adc._result_dtype.itemsize
    vector_bytes = itemsize * adc.vector_size()
    max_space = adc.max_space + 6 * (nroots - 1)
    nvec = 2 * max_space + 8 * nroots + 4
    workspace = nvec * vector_bytes + adc._worker_workspace_bytes
    transition_bytes = itemsize * np.prod(adc._transition_shape(nroots))
    output = len(jobs) * (nroots * vector_bytes + transition_bytes)
    return _process_count(adc, len(jobs), arrays, workspace, output)


def _process_count(adc, njobs, arrays, workspace, output):
    """Count shared arrays once and workspace per process, in bytes."""
    nworkers = _cpu_limit(adc, njobs)
    if nworkers == 1:
        return 1

    # A fresh interpreter cannot reproduce local callbacks or patched methods.
    cls = type(adc)
    if (_worker_class(cls.__name__) is not cls
            or _tensor_backend_ref(adc) is None):
        return 1
    for key in vars(adc):
        if key != 'tensor_backend' and callable(getattr(cls, key, None)):
            return 1

    shared = sum(array.nbytes for array in arrays.values())
    workspace += 192_000_000  # Python interpreter and numerical libraries
    mem_avail = _available_bytes(adc) - shared - 2 * output
    nworkers = min(nworkers, int(mem_avail // workspace))
    scratch = shared + output
    if nworkers < 2 or 2 * scratch > shutil.disk_usage(lib.param.TMPDIR).free:
        logger.info(adc, 'Insufficient memory or scratch for ADC workers')
        return 1
    logger.debug(adc, 'ADC scratch %.1f MB, workspace %.1f MB/worker',
                 scratch / 1e6, workspace / 1e6)
    return nworkers


def reference_arrays(adc, eris, guess):
    """Name reference arrays without materializing disk-backed datasets."""
    data = dict(kpts=adc.kpts, guess=guess, t1_2=adc.t1[0], t1_3=adc.t1[1],
                t2_1=adc.t2[0], t2_2=adc.t2[1])
    for name in _ORBITALS:
        orbitals = getattr(adc, name)
        try:
            data[name] = np.asarray(orbitals)
        except ValueError:  # Unequal orbital counts across k-points
            for k, array in enumerate(orbitals):
                data[f'{name}-{k}'] = np.asarray(array)
    for key in _ChemistsERIs.block_names:
        data[key] = getattr(eris, key, None)
    return {key: x for key, x in data.items() if x is not None}


def worker_arrays(adc, reference, shared):
    """Export only blocks needed by the sector solver."""
    blocks = adc._worker_eri_blocks()
    arrays = {key: value for key, value in reference.items()
              if key not in _ChemistsERIs.block_names or key in blocks}
    if 'ladder' in blocks:
        arrays['ladder'] = adc._t2_ladder
    if isinstance(shared, tuple):
        for i, block in enumerate(shared):
            arrays[f'imds-{i}'] = block
    elif shared is not None:
        arrays['imds'] = shared
    return arrays


def _export(folder, arrays):
    """Stream HDF5 arrays by leading index to limit parent memory usage."""
    for key, array in arrays.items():
        path = folder / (key + '.npy')
        if isinstance(array, np.ndarray):
            np.save(path, array, allow_pickle=False)
        else:
            dest = np.lib.format.open_memmap(
                path, 'w+', dtype=array.dtype, shape=array.shape)
            for i in range(len(array)):
                dest[i] = array[i]
            del dest


def settings(adc):
    """Collect driver settings needed to reconstruct the sector action.

    Args:
        adc: Parent driver whose reference arrays are exported separately.

    Returns:
        dict or None: Serializable options for workers and checkpoints,
            or None for a callback local to the current process. Workers
            recompute automatic chunk sizes locally.
    """
    backend = _tensor_backend_ref(adc)
    if backend is None:
        return None
    keys = ('method', 'exxdiv', 'conv_tol', 'tol_residual', 'max_space',
            'max_cycle', 'compute_properties', 'approx_trans_moments',
            'momentum_chunk_size')
    options = {key: getattr(adc, key) for key in keys + adc._worker_options}
    options['tensor_backend'] = backend
    if adc._chunk_size_manual:
        options['chunk_size'] = adc.chunk_size
    return options


def third_order_singles(adc, eris):
    """Use the sector process launcher for Python-heavy T1(3) contractions."""
    arrays = reference_arrays(adc, eris, None)
    for key in ('oooo', 'vvvv'):
        arrays.pop(key, None)
    result = np.empty_like(adc.t1[0])
    # Tensor and plan caches plus temporary orbital blocks.
    workspace = 160_000_000 + 8 * result.itemsize * adc.nmo**4
    workers = _process_count(adc, adc.nkpts, arrays, workspace, result.nbytes)
    logger.info(adc, 'ADC third-order singles workers = %d', workers)
    if workers == 1:
        context = MomentumContractions(adc, eris)
        for ki in range(adc.nkpts):
            result[ki] = kadc_amplitudes.third_order_single(context, ki)
    else:
        jobs = [(ki, ki, None) for ki in range(adc.nkpts)]
        solve(adc, arrays, jobs, nroots=0, workers=workers, results=(result,))
    return result


def solve(adc, arrays, jobs, nroots, workers, results):
    """Distribute third-order singles or Davidson solves over k points.

    Args:
        adc: Parent driver providing the cell and resource limits.
        arrays (dict): Named tensors exported to read-only memory maps.
            Packing small DF blocks can change this mapping in place.
        jobs: Triples of output position, mesh index and checkpoint path.
        nroots (int): Roots per sector, or zero for T1(3) rows.
        workers (int): Processes to launch with one numerical thread each.
        results (tuple): Parent arrays filled in request order.

    Raises:
        RuntimeError: A child process exited unsuccessfully.
    """
    env = os.environ.copy()
    env.update(dict.fromkeys(_THREAD_ENV, '1'))
    env['PYTHONPATH'] = os.pathsep.join(map(str, sys.path))
    options = settings(adc)
    budget = _available_bytes(adc) / 1e6
    options.update(max_memory=max(1, budget / workers), verbose=adc.verbose)
    with tempfile.TemporaryDirectory(dir=lib.param.TMPDIR) as tmp:
        folder = Path(tmp)
        if nroots > 0:
            adc._prepare_worker_arrays(arrays)
        _export(folder, arrays)
        for i, _, _ in jobs:
            (folder / f'job-{i}').touch()
        request = json.dumps(
            [tmp, adc.cell.dumps(), type(adc).__name__, adc.frozen,
             options, jobs, nroots], default=lambda x: x.tolist())

        def run(rank):
            proc = subprocess.run(
                [sys.executable, '-m', 'pyscf.pbc.adc.kadc_parallel'],
                input=request, env=env, text=True, capture_output=True,
                check=False)
            if proc.returncode:
                raise RuntimeError(
                    f'ADC worker {rank} failed ({proc.returncode})\n'
                    + proc.stdout + proc.stderr)
            return proc.stdout + proc.stderr

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for output in pool.map(run, range(workers)):
                if output:
                    adc.stdout.write(output)
        for i, _, _ in jobs:
            kadc_driver.read_result(folder / f'root-{i}.npz', results, i)


def _load_reference(folder, cell, driver, frozen, options):
    """Reconstruct a local ADC driver from read-only memory maps."""
    data = {}
    for p in folder.glob('*.npy'):
        data[p.stem] = np.asarray(np.load(p, mmap_mode='r'))
    kpts = data['kpts']
    orbitals = {}
    for key in _ORBITALS:
        orbitals[key] = (data[key] if key in data else
                         [data[f'{key}-{k}'] for k in range(len(kpts))])
    cls = _worker_class(driver)
    adc = cls(gto.Cell.loads(cell), kpts=kpts, frozen=frozen, **orbitals)
    backend = options.pop('tensor_backend')
    if backend:
        module, name = backend
        adc.tensor_backend = getattr(import_module(module), name)
    adc.set(nworkers=1, **options)
    adc.t1 = data.get('t1_2'), data.get('t1_3')
    adc.t2 = data['t2_1'], data.get('t2_2')
    adc._t2_ladder = data.get('ladder')
    eris = _ChemistsERIs(adc, data)
    shared = data.get('imds')
    if 'imds-0' in data:
        count = sum(key.startswith('imds-') for key in data)
        shared = tuple(data[f'imds-{i}'] for i in range(count))
    return adc, eris, shared, data.get('guess')


def _worker(folder, cell, driver, frozen, options, jobs, nroots):
    """Claim each k point by removing its job file before starting work."""
    lib.num_threads(1)
    adc, eris, shared, guesses = _load_reference(
        folder, cell, driver, frozen, options)
    compute_singles = nroots == 0
    if compute_singles:
        context = MomentumContractions(adc, eris)

    for i, shift, checkpoint in jobs:
        try:
            (folder / f'job-{i}').unlink()
        except FileNotFoundError:
            continue  # Another worker claimed this k point.

        if compute_singles:
            row = kadc_amplitudes.third_order_single(context, shift)
            np.savez(folder / f'root-{i}.npz', row)
            continue

        guess = None if guesses is None else guesses[i]
        row = kadc_driver.solve_kpoint(adc, eris, shared, shift, nroots, guess)
        np.savez(folder / f'root-{i}.npz', *row)
        kadc_driver.save_result(checkpoint, row)
        del row
        adc._reset_momentum_cache()


if __name__ == '__main__':
    path, *args = json.load(sys.stdin)
    _worker(Path(path), *args)
