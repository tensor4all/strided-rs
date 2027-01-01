#!/usr/bin/env python3
"""Check that a baseline x86-64 build reaches AVX2 and AVX-512 at run time.

The elementwise leaf loops of strided-basic, strided-fused, strided-nn and
strided-multilinear run inside `pulp::Arch::new().dispatch(...)`, which compiles the
inlined loop body once per SIMD level and picks one at run time
(tensor4all/strided-rs#340, #496). This script builds each crate's probe example
in release mode with no `target-cpu` in `RUSTFLAGS`, so the build target is the
x86-64 baseline, runs it, and disassembles it. The flags hold only the `--cfg` that
compiles strided-multilinear's opt-in four-input rows. Each check names a dispatched body and one arithmetic
instruction it must hold: the pulp `V4` version must use it on `zmm` registers
and the `V3` version on `ymm` registers, without an EVEX-encoded instruction or a
mask register, which an AVX2 host cannot decode. The encoding is read from the
instruction bytes: `{evex} vmulps %ymm1,%ymm0,%ymm0` and `vpternlogd` on low
registers name no register that tells them apart. A body that pulp calls without
inlining keeps the baseline instructions and fails the check.

Run with `python3 scripts/check-runtime-simd-dispatch.py` on an x86-64 host with
`objdump`. `--asm FILE` checks an existing `objdump -d -C --insn-width=15` listing
instead of building; the listing must hold the instruction bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# (package, example) pairs whose probes exercise the dispatched bodies below.
PROBES = [
    ("strided-kernel", "runtime_simd_probe"),
    ("strided-multilinear", "simd_probe"),
]

# (dispatched body, instruction): the body's demangled name fragment and one
# arithmetic instruction its loop must vectorize.
CHECKS = [
    ("strided_basic::map_view::map_contiguous", "vsqrtpd"),
    ("strided_basic::map_view::inner_loop_map2", "vaddpd"),
    ("strided_basic::slice_blas::AxpbyBody<f64, 0>", "vmulpd"),
    ("strided_basic::slice_blas::AxpbyBody<f64, 1>", "vmulpd"),
    ("strided_basic::slice_blas::AxpbyBody<f64, 2>", "vmulpd"),
    ("strided_basic::slice_blas::AxpbyBody<f32, 0>", "vmulps"),
    ("strided_basic::slice_blas::AxpbyBody<f32, 1>", "vmulps"),
    ("strided_basic::slice_blas::AxpbyBody<f32, 2>", "vmulps"),
    (
        "strided_basic::slice_blas::AxpbyBody<num_complex::Complex<f64>, 0>",
        "vmulpd",
    ),
    (
        "strided_basic::slice_blas::AxpbyBody<num_complex::Complex<f64>, 1>",
        "vmulpd",
    ),
    (
        "strided_basic::slice_blas::AxpbyBody<num_complex::Complex<f64>, 2>",
        "vmulpd",
    ),
    (
        "strided_basic::slice_blas::AxpbyBody<num_complex::Complex<f32>, 0>",
        "vmulps",
    ),
    (
        "strided_basic::slice_blas::AxpbyBody<num_complex::Complex<f32>, 1>",
        "vmulps",
    ),
    (
        "strided_basic::slice_blas::AxpbyBody<num_complex::Complex<f32>, 2>",
        "vmulps",
    ),
    ("strided_basic::slice_blas::DotBody<f64", "vmulpd"),
    ("strided_basic::slice_blas::DotBody<f32", "vmulps"),
    ("strided_basic::slice_blas::ComplexDotBody64", "vmulpd"),
    ("strided_basic::slice_blas::ComplexDotBody32", "vmulps"),
    ("strided_basic::slice_blas::SquaredNormBody<f64", "vmulpd"),
    ("strided_basic::slice_blas::SquaredNormBody<f32", "vmulps"),
    (
        "strided_basic::slice_blas::SquaredNormBody<num_complex::Complex<f64>",
        "vmulpd",
    ),
    (
        "strided_basic::slice_blas::SquaredNormBody<num_complex::Complex<f32>",
        "vmulps",
    ),
    ("strided_fused::fused::chunk::ReplayBlock<f64>", "vsqrtpd"),
    ("strided_fused::fused::chunk::complex::ReplayComplexBlock<f64>", "vmulpd"),
    ("strided_fused::fused::chunk::complex::ReplayComplexBlock<f32>", "vmulps"),
    ("strided_basic::map_view::inner_loop_map4<f64", "vsqrtpd"),
    ("strided_nn::simd::ShiftGroup>", "vmaxps"),
    ("strided_nn::simd::ScaleGroup>", "vdivps"),
    ("strided_nn::simd::ScaleGroupF64>", "vdivpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::max_into", "vmaxps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::max_into", "vmaxpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::shift_into", "vsubps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::shift_into", "vsubpd"),
    ("strided_nn::softmax_axis::lanes::AddWide<f32>", "vaddpd"),
    ("strided_nn::softmax_axis::lanes::AddWide<f64>", "vaddpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::div_into", "vdivps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::div_into", "vdivpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::add_scalar", "vaddps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::add_scalar", "vaddpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::dot_into", "vmulps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::dot_into", "vmulpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::apply_into", "vmulps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::apply_into", "vmulpd"),
    ("<f32 as strided_nn::softmax_axis::lanes::Lanes>::vjp_rows", "vmulps"),
    ("<f64 as strided_nn::softmax_axis::lanes::Lanes>::vjp_rows", "vmulpd"),
    (
        "strided_nn::row::RowTask<strided_nn::row::softmax::softmax_row_forward<f32>::",
        "vsubps",
    ),
    (
        "strided_nn::row::RowTask<strided_nn::row::softmax::softmax_row_vjp<f32>::",
        "vaddpd",
    ),
    (
        "strided_nn::row::RowTask<strided_nn::row::softmax::softmax_row_forward<f64>::",
        "vsubpd",
    ),
    (
        "strided_nn::row::RowTask<strided_nn::row::softmax::softmax_row_vjp<f64>::",
        "vaddpd",
    ),
    ("strided_multilinear::simd::RowF64<", "vmulpd"),
    ("strided_multilinear::simd::RowF32<", "vmulps"),
    # The widest row, compiled by `FOUR_INPUT_CFG`: four inputs, all lane slices.
    ("strided_multilinear::simd::RowF64<4, 15>", "vmulpd"),
    ("strided_multilinear::simd::RowF32<4, 15>", "vmulps"),
    ("strided_basic::reduce_view::FoldContiguous<f64", "vcmpunordpd"),
    ("strided_basic::reduce_view::SweepBlock<f64", "vcmpunordpd"),
    ("strided_basic::norm_reduce::FoldSlice<", "vaddpd"),
    (
        "strided_basic::norm_reduce::FoldSliceFast<strided_basic::norm_reduce::BlueAcc<false>, f64",
        "vaddpd",
    ),
    ("strided_basic::norm_reduce::SweepRun<", "vaddpd"),
    ("strided_basic::norm_reduce::SweepRunInit<", "vaddpd"),
    (
        "strided_basic::erased::reduce_kernel::LanesContiguous<f64, strided_basic::erased::reduce_kernel::MaxKernel>",
        "vcmpunordpd",
    ),
    (
        "strided_basic::erased::reduce_kernel::LanesContiguous<f64, strided_basic::erased::reduce_kernel::MinKernel>",
        "vcmpunordpd",
    ),
    (
        "strided_basic::erased::reduce_kernel::ScalarCombineBlock<f64, strided_basic::erased::reduce_kernel::MaxKernel>",
        "vcmpunordpd",
    ),
    (
        "strided_basic::erased::reduce_kernel::ScalarCombineBlock<f64, strided_basic::erased::reduce_kernel::MinKernel>",
        "vcmpunordpd",
    ),
]

LEVELS = [("V4", "zmm"), ("V3", "ymm")]

# strided-multilinear's opt-in to its four-input lane rows (`FOUR_INPUT_LANES`).
FOUR_INPUT_CFG = "--cfg strided_four_input_lanes"

# An AVX-512 instruction by its text: objdump's `{evex}` marker, or a mask register
# (`kmovw` and its kind are VEX-encoded, so their bytes do not tell).
AVX512_TEXT = re.compile(r"\{evex\}|%k[0-7]\b")

# The prefixes that may precede EVEX: segment overrides and the address size.
EVEX_MAY_FOLLOW = {"26", "2e", "36", "3e", "64", "65", "67"}

# `  addr:<tab>bytes<tab>text`, the bytes as two-digit groups.
INSTRUCTION = re.compile(r"^\s*[0-9a-f]+:\t((?:[0-9a-f]{2} )+)\s*\t(.*)$")

FUNCTION = re.compile(r"^[0-9a-f]+ <(.*)>:$")


# One instruction: its encoding bytes and its text.
Instruction = tuple[list[str], str]


def parse_functions(listing: str) -> dict[str, list[Instruction]]:
    """Map each function of an objdump listing to its instructions."""
    functions: dict[str, list[Instruction]] = {}
    current: list[Instruction] | None = None
    for line in listing.splitlines():
        match = FUNCTION.match(line)
        if match:
            current = functions.setdefault(match.group(1), [])
            continue
        if current is None or "\t" not in line:
            continue
        match = INSTRUCTION.match(line)
        if match is None:
            raise ValueError(f"no instruction bytes in the listing line {line!r}")
        current.append((match.group(1).split(), match.group(2).strip()))
    return functions


def needs_avx512(instruction: Instruction) -> bool:
    """Whether an AVX2 host cannot decode this instruction.

    In 64-bit code 0x62 as the first byte after the prefixes is always EVEX.
    """
    encoding, text = instruction
    opcode = next((byte for byte in encoding if byte not in EVEX_MAY_FOLLOW), None)
    return opcode == "62" or AVX512_TEXT.search(text) is not None


def failures(functions: dict[str, list[Instruction]]) -> list[str]:
    """Every (body, level) pair whose dispatched version lacks its instruction."""
    missing = []
    for body, instruction in CHECKS:
        for level, register in LEVELS:
            candidates = [
                name
                for name in functions
                if f"::{level}>::vectorize" in name and body in name
            ]
            found = any(
                text.startswith(instruction) and register in text
                for name in candidates
                for _, text in functions[name]
            )
            if level == "V3":
                missing += [
                    f"{name}: a V3 body holds the AVX-512 instruction {entry[1]}"
                    for name in candidates
                    for entry in functions[name]
                    if needs_avx512(entry)
                ]
            if not found:
                missing.append(
                    f"{body}: no {level} version uses {instruction} on {register} "
                    f"({len(candidates)} dispatched instances)"
                )
    # Two checks may name the same body.
    return list(dict.fromkeys(missing))


def build_probes() -> list[pathlib.Path]:
    """Build every probe example against the baseline target."""
    env = dict(os.environ)
    # The baseline target: no `-C target-cpu`, from the environment or config.
    env["RUSTFLAGS"] = FOUR_INPUT_CFG
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env.pop("CARGO_BUILD_RUSTFLAGS", None)
    jobs = os.environ.get("CHECK_SIMD_JOBS")
    executables: list[pathlib.Path] = []
    for package, probe in PROBES:
        command = [
            "cargo",
            "build",
            "--release",
            "-p",
            package,
            "--example",
            probe,
            "--message-format=json",
        ]
        if jobs:
            command += ["-j", jobs]
        output = subprocess.run(
            command, cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE, text=True
        ).stdout
        found = None
        for line in output.splitlines():
            message = json.loads(line)
            if (
                message.get("reason") == "compiler-artifact"
                and message.get("target", {}).get("name") == probe
                and message.get("executable")
            ):
                found = pathlib.Path(message["executable"])
        if found is None:
            raise RuntimeError(f"cargo did not report the {probe} executable")
        executables.append(found)
    return executables


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asm", type=pathlib.Path, help="check an existing listing")
    args = parser.parse_args()
    if args.asm:
        listing = args.asm.read_text()
    else:
        listing = ""
        for probe in build_probes():
            subprocess.run([str(probe)], check=True)
            listing += subprocess.run(
                ["objdump", "-d", "-C", "--insn-width=15", str(probe)],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout
    missing = failures(parse_functions(listing))
    for line in missing:
        print(f"FAIL {line}")
    if missing:
        return 1
    print(f"ok: {len(CHECKS)} dispatched bodies reach AVX2 and AVX-512")
    return 0


if __name__ == "__main__":
    sys.exit(main())
