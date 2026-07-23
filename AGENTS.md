# Repository instructions

This repository is an optimization lab for the Ascend Operator Challenge S9. Keep changes small, measurable, and easy to revert.

## Fixed target

- Target CANN Community Edition 8.5.0 and Ascend 910B (`ascend910b`) unless the task explicitly changes the target.
- Treat the organizer's latest S9 starter package and evaluation environment as authoritative.
- Keep each operator under `operators/<lowercase-op>/` with its own `op_host`, `op_kernel`, tests, and notes.
- Build one selected operator per CMake build directory. Do not mix generated artifacts from different operators.

## Development order

1. Establish a generic, readable correctness implementation.
2. Pass all available accuracy and edge-case tests.
3. Record an official-runner benchmark.
4. Change one optimization variable at a time and benchmark again.
5. Keep a generic fallback when adding a shape- or dtype-specialized fast path.

Never hard-code hidden or visible contest cases. A fast path may recognize a legitimate shape class, but it must have a correct fallback and corresponding tests.

## Authoring boundary

- Leave the first `Greater` kernel implementation to the repository owner.
- Do not create or replace `operators/greater/op_kernel/greater.cpp` unless the user explicitly asks for implementation.
- Before that explicit request, help with Ascend C concepts, host/tiling scaffolding, code review, tests, diagnostics, profiling, and benchmark interpretation.
- Once the owner provides a first draft, preserve its learning value: explain proposed changes and keep optimization patches narrow.

## Ascend C rules

- Prefer `TPipe` and `TQue` for the first implementation. Their queue operations already express the normal MTE2 → Vector/Cube → MTE3 dependencies.
- Add manual `SetFlag`/`WaitFlag`, `PipeBarrier`, or cross-core synchronization only when a concrete dependency requires it and profiling justifies it. Do not layer redundant manual barriers over queue synchronization.
- Account for every UB allocation, queue depth, double buffer, temporary tensor, and 32-byte alignment. Document the budget beside non-obvious tiling logic.
- Derive core count and UB size from platform information on the host side. Do not assume every available core should be used for tiny tensors.
- Handle tails explicitly. Never issue a GM access beyond the logical allocation merely to satisfy alignment.
- Keep Scalar-side work out of the steady-state tile loop unless it is required to schedule work.

## CMake and generated files

- Keep the top-level build on CANN 8.5.0's packaged `ASC` CMake API: `find_package(ASC)`, `npu_op_package`, `npu_op_code_gen`, `npu_op_library`, and `npu_op_kernel_library`.
- Put machine-specific CANN paths in the environment or `CMakeUserPresets.json`; never commit absolute user paths.
- Do not check in CMake output, generated aclnn code, profiler dumps, installed vendor files, `.run` packages, or submission ZIPs.
- Do not edit generated msOpGen/CANN files as the source of truth. Edit the checked-in operator sources and regenerate.

## Verification

Run the smallest relevant checks first:

```bash
./scripts/doctor.sh
cmake --preset metadata
cmake --build build/metadata --target metadata
```

On a Linux 910B host with CANN configured:

```bash
./scripts/doctor.sh --device
./scripts/build.sh greater
./scripts/benchmark.sh --op greater --case-dir /path/to/case_910b/Greater --case 1
```

Do not claim device correctness or a speedup without logs from the target NPU environment. Compare performance only under the same device, CANN version, runner, cases, and profiling settings.

## Benchmark and submission evidence

- Follow the official runner's warmup and aggregation policy. Keep raw output and a concise result record with commit, CANN version, device, case, and timing.
- A benchmark regression is not justified by cleaner code alone; call it out explicitly.
- Stage submissions only from a clean Git commit unless the user explicitly asks for a dirty snapshot.
- The submitted `op_host`, `op_kernel`, and `custom_*.run` must come from the same commit. Record their hashes in the staging manifest.
- Use the organizer-provided ZIP tool for the final archive.
