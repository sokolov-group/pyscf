# Periodic ADC development guide

The public restricted drivers are `KRADCBase`, `KRADCIP`, `KRADCEA` and
`KRADCEE`. Import them from `pyscf.pbc.adc`. The abstract `KADCBase` drives
the calculation for any reference family. Periodic unrestricted ADC is
still to be implemented.

Choose the ADC type when constructing the solver. For example, given a
converged periodic KRHF reference `kmf`, solve for three ionization roots
at the first k point with

```python
from pyscf.pbc.adc import KRADCIP

model = KRADCIP(kmf)
energies, vectors, strengths, amplitudes = model.kernel(nroots=3, kptlist=[0])
```

Use `KRADCEA` for attachment or `KRADCEE` for neutral excitations. For EE,
`kptlist` selects momentum transfers and the last two results are oscillator
strengths and transition densities.

### Inspect the ground-state amplitudes

Every excitation calculation computes the reference amplitudes and
correlation energy. After the run above, inspect `model.t1`, `model.t2`
and `model.e_corr` directly. No separate preparation call is needed.

For a reference check without Davidson iteration, use
`model.kernel(nroots=0)`. This returns the correlation energy in Hartree
per primitive cell and clears any saved excitation results. For an FNO
driver, zero roots select the ground-state density and return the
truncated correlation energy for each cutoff.

## Read the package by responsibility

Import the solvers from `pyscf.pbc.adc`. All three inherit directly from
`KRADCBase` in [kadc_rhf.py](kadc_rhf.py). Choose a solver, then set
`method` to `'adc(2)'`, `'adc(2)-x'` or `'adc(3)'`.

| Solver | Packed blocks | Meaning of `kshift` |
| --- | --- | --- |
| `KRADCIP` | 1h and 2h1p | Removed electron momentum |
| `KRADCEA` | 1p and 2p1h | Attached electron momentum |
| `KRADCEE` | 1h1p and 2h2p | Hole-minus-particle momentum transfer |

`solve_kpoint` runs the same three stages for each sector.

1. **Prepare the ADC matrix action.** `get_imds` builds the stored
   singles intermediate. IP applies the removal-pole sign when forming
   the matrix action. EE-ADC(3) also accumulates singles terms during
   the matrix product. `gen_matvec` supplies the complete action and a
   Davidson preconditioner.
2. **Solve for the requested roots.** Davidson applies the matrix action
   to successive trial vectors. The full singles–doubles matrix stays
   implicit.
3. **Evaluate properties.** `get_properties` projects IP and EA roots
   onto transition orbitals. For EE, it builds singlet transition
   densities and evaluates the selected oscillator strength operator.

The charged workflow follows Banerjee and Sokolov
([2019, Sec. III A](https://doi.org/10.1063/1.5131771) and
[2022, Sec. 2](https://doi.org/10.1021/acs.jctc.2c00565)).
The neutral terms use the spin-free contractions in `pyscf.adc.radc_ee`.
The intermediate-state representation is described by
[Schirmer and Trofimov (2004)](https://doi.org/10.1063/1.1752875).

### Trace a calculation

Start with `kernel` in [kadc_driver.py](kadc_driver.py). It calls
`_compute_amplitudes_and_energy` in [kadc_rhf.py](kadc_rhf.py). There, `_ensure_scf`
runs KRHF only if orbital data are missing. The driver reuses supplied MO
integrals or calls `ao2mo`, then calls `compute_amplitudes` and
`correlation_energy` with the same integrals.

Next, `solve_kpoints` calls `get_shared_imds` once for the pending jobs.
For IP and EA, each sector builds only its own singles block.
EE shares occupied and virtual corrections
when memory allows and calls `get_imds` for each momentum transfer.
Each pending sector builds its matrix action once. Davidson reuses it
to evaluate trial vectors. A reference-only call stops after the
correlation energy.

```mermaid
flowchart TD
    start["kadc_driver.py · kernel"] --> ref["kadc_rhf.py · _compute_amplitudes_and_energy"]
    ref --> eri["Reuse integrals or call ao2mo"]
    eri --> amp["compute_amplitudes and correlation_energy"]
    amp -->|ground state only| corr["Return e_corr"]
    amp -->|positive root count| jobs["kadc_driver.py · solve_kpoints"]
    jobs -->|pending sectors| common["get_shared_imds"]
    common -->|serial| one["kadc_driver.py · solve_kpoint"]
    common -->|parallel| workers["kadc_parallel.py · workers"]
    workers --> one
    one --> action["ADC driver · gen_matvec"]
    action --> davidson["lib.linalg_helper · davidson_nosym1"]
    davidson -->|trial vector| sigma["Apply matrix to vector"]
    sigma -->|matrix product| davidson
    davidson --> roots["Normalize roots and evaluate requested properties"]
    roots --> output["kernel stores the results"]
    jobs -->|all rows restored| output
    output --> log["Report roots"]
```

| File | Where to look |
| --- | --- |
| [kadc_driver.py](kadc_driver.py) | `kernel` controls the run. `solve_kpoints` restores checkpoints and schedules momenta. `solve_kpoint` prepares the action, calls Davidson and evaluates properties. Reporting supports aligned tables and CSV. |
| [kadc_rhf.py](kadc_rhf.py) | `KRADCBase` prepares KRHF orbitals, frozen masks, padding and reference data. |
| [kadc_ao2mo.py](kadc_ao2mo.py) | `AO2MO` transforms integrals in memory, on disk or by density fitting. `_ChemistsERIs` owns the resulting blocks. |
| [kadc_amplitudes.py](kadc_amplitudes.py) | Ground-state singles and doubles, the virtual ladder, scratch storage and correlation energy. |
| [kadc_parallel.py](kadc_parallel.py) | Estimates worker memory, shares arrays and launches independent sector jobs. A single sector runs in the main process. |

### Follow a tensor contraction

[kadc_rhf_terms.py](kadc_rhf_terms.py) contains the restricted IP and EA
singles, matrix-action and transition contractions, the analogous EE
terms, and the third-order ground-state singles table. Sections are
labeled by ADC type and calculation stage. For example, follow
`EE_SIGMA_3` from `KRADCEE.matvec` through `accumulate_ee_terms` to see
how the term coefficients, orbital indices and Bloch momenta enter the
matrix product.

[kadc_rhf_lib.py](kadc_rhf_lib.py) contains the shared vector packing,
charged matrix action and default contraction callable. All three solvers
use `MomentumContractions` from [kadc_momentum.py](kadc_momentum.py) for
k-conserving tensor operations.

### CPU and memory defaults

Leave `nworkers=None` to use the available CPUs. Each stage respects the
PySCF thread count, CPU affinity, number of pending k points and estimated
memory per worker. A positive `nworkers` caps concurrency across stages.
Use `nworkers=1` to avoid process startup costs on small meshes.

With the stock 4000 MB PySCF default, ADC budgets 80% of available RAM
at construction plus current process usage. Linux uses `MemAvailable`
and checks the cgroup v2 memory limit when exposed at the cgroup root.
To specify a budget, set `PYSCF_MAX_MEMORY` before starting Python or set
`model.max_memory` in MB after construction. Other inherited memory budgets
are retained. The scheduler checks free memory again before starting work.
These estimates cannot enforce a hard memory limit.

Batched first- and second-order amplitudes and the shared EE one-body
corrections use threads on disjoint momentum slices. Low-memory streaming
paths remain serial. Full ADC(3) transition moments use a separate process
stage for third-order singles. IP and EA build singles inside each sector
job, skipping unrequested momenta. Sector workers use one numerical thread
each and claim more jobs as they finish. Insufficient scratch space or a
local callback selects the in-process path. INFO logs show the process
counts and DEBUG logs show thread counts.

### Trace a worker request

The driver declares its required integral blocks in `_worker_eri_blocks()` and
estimates extra memory via `_worker_workspace_bytes`. The scheduler accounts
for the shared arrays and Davidson vectors separately. Only EE adds
`density_gv` and `oscillator_strength_mode` to `_worker_options` and may
pack small density-fitted `ovvv` blocks before export. The worker reopens
the arrays, reconstructs the public driver and calls `solve_kpoint` directly.

For IP or EA, `build_sigma_contraction` in `kadc_rhf_lib.py` selects a
size for `iter_kpoint_batches`. If one assignment exceeds the budget,
the driver applies the streamed contractions, using orbital slices
where needed. Both paths first apply the ADC(2)
terms, then the doubles interactions for ADC(2)-x and ADC(3), and
finally the ADC(3) corrections to the singles–doubles couplings.
The shared charged action applies the finite-size correction and pole sign once.

Momentum contractions use optimized PySCF `einsum` by default. To select
another backend, assign an einsum-compatible callable, for example
`model.tensor_backend = np.einsum`. To set a class-wide default, assign
`KRADCBase.tensor_backend = staticmethod(my_einsum)`. Module-level functions
can run in subprocess workers and are recorded in checkpoints by import
path. Local callbacks run in the parent process without checkpoint reuse.

### Follow the density and frozen natural orbital workflow

Frozen natural orbitals (FNOs) reduce the virtual space. Choose
`KRADCIPFNO`, `KRADCEAFNO` or `KRADCEEFNO` explicitly. Each combines the
shared FNO workflow with its ADC class. Supply truncation controls as
keywords, for example `model.kernel(2, pct_occ=0.95, kptlist=[0])`.
FNO calculations rebuild integrals as the orbital space changes. In a
cutoff scan, scalar settings apply to every run. Supply nonempty lists
of equal length for settings that vary together.

```mermaid
flowchart TD
    ref["kadc_fno.py · make_ss_rdm1"] -->|ground density| gs["kadc_rhf_properties.py · make_ref_rdm1"]
    ref -->|selected charged roots| states["kadc_rhf_properties.py · make_rdm1"]
    states --> ip["add_ip_density"]
    states --> ea["add_ea_density"]
    ip --> avg["Average selected densities"]
    ea --> avg
    gs --> fno["kadc_fno.py · make_fno"]
    avg --> fno
    fno --> solve["Solve in the retained space"]
    solve --> correction["Store canonical minus truncated energies"]
```

| File | Where to look |
| --- | --- |
| [kadc_rhf_properties.py](kadc_rhf_properties.py) | Shared IP/EA transition moments and pole strengths. `make_rdm1` selects saved roots for state densities, using the separate IP and EA contractions and a shared reference doubles trace. |
| [kadc_fno.py](kadc_fno.py) | Selects densities, diagonalizes the virtual density block, truncates and semicanonicalizes orbitals, and calls `compute_correction` for each cutoff. |

`_KRADCFNO._scan_thresholds` reuses a canonical density across cutoffs.
Only `_ChargedFNO` matches quasiparticle poles and stores `delta_e_qp`.
EE oscillator strengths do not enter the quasiparticle filter.

Use `ref_state=None` for a ground density, the only FNO density available
for EE. For IP or EA, `ref_state=([0], [1])` selects the first root in
sector 1. Include sector 1 in `kptlist`. With the default `if_ref_qp=True`,
root indices count only poles above `is_qp`. Set it to `False` to count all
roots. To average root 0 in sector 1 and root 2 in sector 0, use
`ref_state=([[0], [2]], [1, 0])` and request enough roots in each sector.

## Read the results

`kernel` on a conventional excitation driver returns four arrays in the
order below. A result row is a position in `kptlist`. For `kptlist=[1, 0]`,
row 0 represents sector 1. Check `model.converged` for each requested root.

| Attribute | IP and EA | EE |
| --- | --- | --- |
| `E` | Ionization or attachment energies in Hartree | Excitation energies in Hartree |
| `U` | Charged eigenvectors | Neutral eigenvectors |
| `P` | Pole strengths | Oscillator strengths |
| `X` | Spectroscopic amplitudes | Transition densities |

The charged notation follows Banerjee and Sokolov
[2022, Eqs. (4)–(8)](https://doi.org/10.1021/acs.jctc.2c00565).
Their `M` is the effective Hamiltonian and `Y` denotes eigenvectors
stored here as rows in `U`. For one result row, `U[row].T` gives the
column convention. For IP and EA, `get_trans_moments` returns the
transition matrix denoted by `T` in the paper. Only EE stores `model.T`,
a flattened view of the transition densities.

## Why separate charged and neutral actions?

A hole is an electron removed from an occupied orbital. A particle is an
electron placed in a virtual orbital. Each sector fixes one crystal
momentum modulo a reciprocal lattice vector. The following axes describe
the stored restricted tensors before C-order flattening.

| Sector | Fixed momentum | Singles axes | Doubles axes |
| --- | --- | --- | --- |
| IP | Removed electron | `i` | `ka, kj, a, j, k` |
| EA | Added electron | `a` | `ki, ka, i, a, b` |
| EE | Hole minus particle | `ki, i, a` | `ki, kj, ka, i, j, a, b` |

For IP and EA, the singles momentum is fixed. Build the one-hole or
one-particle matrices for the mesh once and select one block per sector.
The charged batched action enumerates two independent doubles momenta.
IP and EA use different contractions and exchange partners. Only IP
reverses the overall removal-pole sign.

For EE, fixing a transfer still leaves the hole momentum free. Two
different particle-hole pairs with the same transfer can couple, including
at zero transfer. The EE driver can reuse occupied and virtual corrections
across transfers when memory permits. It assembles the pair-space singles
matrix for each transfer. Its doubles have three independent momenta.
The charged loop bounds and the charged transition operator therefore do
not apply. EE uses its own singlet metric and transition densities.

For the charged conventions, see Banerjee and Sokolov
[2021, Sec. III](https://doi.org/10.1063/5.0040317) and
[2022, Eqs. (4)–(8)](https://doi.org/10.1021/acs.jctc.2c00565).
The EE tables follow the molecular implementation in
`pyscf.adc.radc_ee`. See `KRADCEE._momentum_maps` for the transfer sign.

## Charged poles and orbital phases

Rephasing an MO changes tensor components. A particle carries its MO phase
and a hole carries the conjugate phase. The Hamiltonian action must return
the same configuration phases as its trial vector. The transition matrix
maps these to orbital phases, which cancel in the squared amplitudes.

Right eigenvectors from nonsymmetric Davidson can be nonorthogonal at a
degenerate pole. With properties enabled, the charged solver normalizes
the stored roots in the spin metric. Within consecutive roots differing
from the first by at most `1e-10` Hartree, it solves the small generalized
eigenproblem for the transition overlap using the metric Gram matrix.
The resulting basis orders strengths from largest to smallest. The sum
over the complete degenerate space is independent of that basis. Request
enough roots to include the full multiplet. See `test/test_kadc_phases.py`.

Checkpoint entries are reused only when the reference, solver settings
and stored data match. Incompatible rows are recomputed.

## Choose a log format

At PySCF INFO verbosity the default `table_format='aligned'` centers the
columns between title and footer lines. For unpadded, quoted CSV records
inside the same PySCF log, use

```python
model.set(verbose=4, table_format='csv')
```

This changes only table records. Other PySCF messages still use the
driver's output stream. To obtain just a table as a list of strings, use
`pyscf.pbc.adc.kadc_driver.table_lines(data, table_format='csv')`.
Short columns are padded with empty fields.

## Find a physical quantity

| Quantity at one momentum | IP or EA | Singlet EE |
| --- | --- | --- |
| Stored singles intermediate | `get_imds(eris)[kshift]` | `get_imds(eris, kshift)` |
| Transition operator | `get_trans_moments(kshift)` gives one row per MO | `get_trans_moments(kshift, U)` gives transition densities for the supplied roots |
| Properties `P, X` | Spectroscopic factors and amplitudes | Oscillator strengths and transition densities |
| Saved root vectors as columns | `model.U[row].T` | `model.U[row].T` |

For example, after the IP calculation above, recompute the properties
without modifying the saved roots. The row is a position in `kptlist`,
while `kshift` is an index into the original mesh.

```python
row, kshift = 0, 0
U = model.U[row].T.copy()
P, X = model.get_properties(kshift, U, nroots=U.shape[1], energies=model.E[row])
```

IP and EA normalize the supplied columns in place and can rotate
degenerate roots when energies are supplied. EE needs matching positive
excitation energies for new vectors.

## Calling the low-level interfaces

All three ADC types accept `imds=` in `get_diag` and `matvec`. For IP and EA,
pass all singles blocks from `get_imds`. For EE, supply the particle–hole
matrix for the selected momentum transfer. Use `gen_matvec` to prepare
both the callable and the diagonal from the same intermediates.

The charged `_mask_frozen` helper takes a replacement value through
`const`. Use zero for trial vectors and a large positive energy for a
Davidson diagonal. `make_ref_rdm1` is available on all KRHF drivers.
Only IP and EA expose `make_rdm1` for charged states.

## Add a reference family

Start a future `KUADCBase` directly from `KADCBase` in a separate
`kadc_uhf.py` module. Keep the KUHF reference and spin labels intact.
`KRADCBase._init_from_scf` converts nonrestricted references with
`to_rhf()`. Its orbital dimensions, padding, and spin factors assume a
restricted reference.

1. Bind the reference, mesh, logging and memory settings. Call
   `_init_solver_settings('adc_kadc_UADC_')` for a fresh object. Implement
   `_compute_amplitudes_and_energy(eris)` to populate amplitudes and `e_corr` and return
   the integral owner. Verify `kernel(0)` first.
2. Define a packing order for each ADC type, including mixed-spin blocks,
   and document the momentum implied by every omitted index. Implement
   `vector_size()`, `_result_dtype` and `_transition_shape(nroots)`.
   The restricted drivers declare `_transition_axes` with `None` for
   the root axis, which is filled with the requested root count.
   The solver allocates one common vector length across requested sectors.
   Use `_project_guess(vector, kshift)` for inactive entries in padded
   layouts. The input is a private writable vector.
3. Set `_strength_label` on each concrete excitation driver. Implement
   `gen_matvec(kshift, imds, eris)` returning an action and diagonal in
   identical packing order. Override `get_shared_imds` for reusable tensors
   and `_reset_momentum_cache` for any cached maps. The two-block helper is
   optional. The molecular `pyscf.adc.uadc_ip` packs two singles and four
   doubles spin blocks, for example.
4. Use `_root_columns` to expose root vectors in the intended metric. Implement
   `get_properties(kshift, U, nroots, *, energies)`. Evaluate spin channels
   explicitly. The factor of two in restricted charged pole strengths
   assumes equivalent channels.
5. The default `_parallel_backend` selects serial execution. A family
   enabling workers or checkpoints must supply `settings`,
   `reference_arrays`, `worker_arrays`, `worker_count` and `solve`.
   Include every spin block and packing convention in the checkpoint
   identity. A worker must reconstruct the original spin-resolved reference.

Use `test/test_kadc_driver.py` for a small synthetic example of the driver
interface. For physical validation compare a Gamma-only open-shell case
with molecular UADC, the closed-shell limit with KRADC, and a nonzero
momentum sector with a commensurate supercell. Check energies, transition
properties, frozen orbitals and serial versus parallel results separately.

## Find a regression test

| Question | Tests in [test/](test/) |
| --- | --- |
| Does the reference match MP2 or MP3? | [test_ground_state_energy.py](test/test_ground_state_energy.py), [test_kadc.py](test/test_kadc.py) |
| Are charged energies and strengths correct? | [test_k_ip.py](test/test_k_ip.py), [test_k_ea.py](test/test_k_ea.py), [test_kadc_phases.py](test/test_kadc_phases.py) |
| Do k-point and supercell results agree? | [IP](test/test_k_vs_supercell_ip.py), [EA](test/test_k_vs_supercell_ea.py), [larger IP](test/test_k_vs_supercell_ip_highcost.py), [larger EA](test/test_k_vs_supercell_ea_highcost.py) |
| Are neutral energies, properties and parallel results consistent? | [test_k_ee.py](test/test_k_ee.py), [test_k_ee_orders.py](test/test_k_ee_orders.py), [test_k_ee_parallel.py](test/test_k_ee_parallel.py) |
| Are APIs, examples and reference-independent hooks working? | [test_kadc_api.py](test/test_kadc_api.py), [test_kadc_driver.py](test/test_kadc_driver.py) |
| Do integral backends and contraction paths agree? | [test_kadc_integrals.py](test/test_kadc_integrals.py), [test_kadc_batch.py](test/test_kadc_batch.py) |
| Do FNO truncations and corrections agree with reference results? | [test_kadc_fno.py](test/test_kadc_fno.py) |

Run the package tests from the PySCF repository root with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m unittest discover -s pyscf/pbc/adc/test -v
```
