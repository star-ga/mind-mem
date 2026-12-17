# Native kernel library: float policy, measurement, identity and lifecycle (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. No code of this section exists. No performance claim. Existing technical and release requirements remain in force.

Scope: the optional native kernel library that `src/mind_mem/mind_ffi.py` loads with `ctypes`. Its reference source is `lib/kernels.c`, a C backend today. The MIND sources in `mind/` are migration work and are not a replacement (see `mind/README.md`). No entry changes storage, the block format or the Python fallback. With no library present, every result stays as it is. Each pointer to the compiler roadmap names an entry title. Those entries are in its section "Deterministic numbers, parallel loops, trap records and library base (2026-12-01)".

Shared acceptance: each check has a planted control that turns it red. It also has a positive control that shows the check can see what it looks for. The target claim is the same SHA-256 of the result bytes on CPU, GPU, TPU and NPU. This repository has no device path. Thus GPU, TPU and NPU stay UNVERIFIED here, and the CPU record is the only record. A changed result byte fails the check. No address and no clock value enters a hash.

## Kernel library under the float policy (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. It follows the entry "Float fusion policy and bit-equal function versions (2026-12-01)" of the compiler roadmap. Earliest release: after the 5.0.4 publication for the tests and the build line. The check on a library emitted from MIND comes later.

Owned work: the f32 kernels use no fused multiply-add unless a named operation asks for it. The documented build line of `lib/kernels.c` uses `-O3 -march=native`, and the library does not record if a compiler fused an operation. The opt-in native ABI gate builds the same source with other flags. This entry makes both build lines keep contraction off. It adds an image check that reads the built library for fused instructions on x86-64 and AArch64. Each kernel with a multiply followed by an add gets two inputs, found by exact arithmetic. The fused result and the unfused result differ on them. The report lists each call of the C math library (`logf`, `expf`), because the fused-operation rule does not fix the last bit of those calls. The oracle of each kernel is its own scalar build with contraction off. The Python fallback is no oracle for f32 bytes, because it computes in double precision. A library emitted from MIND takes the same check.

Acceptance: a library built with contraction on turns the image check red (planted control). A small object with a known fused instruction turns it red (positive control). The stored input pairs give one result on a build with contraction off. The check reads the built file, not the source.

## Kernel bench on the measurement controls (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. It follows the entry "Measurement controls for performance gates (2026-12-01)" of the compiler roadmap. No compiler change. Earliest release: after the 5.0.4 publication.

Owned work: `benchmarks/bench_kernels.py` takes the measurement controls. A control row runs the same library against itself and gives the noise band of the run. The harness discards two warm-up runs for each library. It reports the best time and the median, and each column names its statistic. Each row records the low 16 bits of the start address of each array. Three placed copies of each input run in interleaved order. The baseline and the library run in one process. The row label names the loaded library by its identity, not by a fixed text. The entry "Library identity check by content hash (2026-12-01)" defines that identity. The run writes its raw rows to a file. The report shows wins and losses.

Acceptance: the control row gives an interval that contains 1.00. A planted slow-down (the same call made twice) fails the gate. No performance claim comes from a run with a failed control. A run that finds no library says so and prints no ratio.

## Library identity check by content hash (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. It follows the entry "Build record: content identity, checksums and embedded files (2026-12-01)" of the compiler roadmap. Earliest release: after the 5.0.4 publication for the file hash. The build-record hash follows the compiler release that writes it.

Owned work: the loader identifies a library by the SHA-256 of its file. Today the check compares only the major and minor numbers, writes a warning and loads the library anyway. The C reference exports no version symbol, so a library built from it gives the check nothing to read. This entry adds one checksum file at a stable name beside the library, in `sha256sum -c` format. The loader hashes the file where `resolve_allowlisted_lib` admits it. It reports match, mismatch or no record, with the hash. Whether a mismatch refuses the native load or only warns is an owner decision, recorded before code. The Python fallback is the answer in both cases. Later, a library emitted from MIND can export the hash of its build record, and the loader compares that value too. Signing stays signed (opt-in) and is not part of this entry.

Acceptance: a library with one changed byte gives mismatch (planted control). A library with a matching record loads and reports match. A library with no record reports no record. The checksum file verifies with `sha256sum -c`. With no library present, no result changes.

## Kernel library lifecycle (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. It follows the entry "Export lifecycle for native libraries (2026-12-01)" of the compiler roadmap. Earliest release: after the 5.0.4 publication for the loader rules. The rule for a library emitted from MIND follows the compiler text.

Owned work: lifecycle rules for the library handle. Today `get_kernel` keeps a module-level handle with no lock, and the loader calls no init or shutdown export. Server threads can reach it at the same time. This entry states and tests these rules. One load and one init happen for each process, even when many threads ask at once. A library that exports init and shutdown calls gets one init call before the first kernel call and one shutdown call at exit. The kernels of the C reference hold no global state. They write only to buffers of the caller. Thus the library accepts calls from several threads. A library emitted from MIND follows the thread rule that the compiler roadmap entry "Export lifecycle for native libraries (2026-12-01)" plans.

Acceptance: a test starts many threads against a handle that counts init calls, and the count is 1. The library refuses a kernel call before init. A second load in one process returns the same handle. A library with no init export loads as it does today. Concurrent calls to the C reference with different inputs give the same bytes as serial calls on CPU. A library emitted from MIND takes the thread rule of the compiler entry. A call from a second thread there is a refusal and never a data race.
