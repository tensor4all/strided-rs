#!/usr/bin/env python3
"""Self-contained tests for scripts/check-runtime-simd-dispatch.py.

Run with `python3 scripts/test-check-runtime-simd-dispatch.py`; no pytest needed.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "check-runtime-simd-dispatch.py"


def load_module():
    spec = importlib.util.spec_from_file_location("check_runtime_simd", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# Encodings of the synthetic lines: any VEX or legacy one serves, and EVEX.
VEX = "c5 fc 59 c1"
EVEX = "62 f1 7c 28 59 c1"


def listing(bodies: dict[str, list[str]]) -> str:
    """An `objdump -d -C --insn-width=15` listing; a text may bring its own bytes."""
    lines = []
    for address, (name, instructions) in enumerate(bodies.items()):
        lines.append(f"{address:016x} <{name}>:")
        for text in instructions:
            if "\t" not in text:
                text = f"{VEX} \t{text}"
            lines.append(f"  {address:x}:\t{text}")
        lines.append("")
    return "\n".join(lines)


def full_listing(module, drop: str | None = None) -> str:
    bodies = {}
    for body, instruction in module.CHECKS:
        for level, register in module.LEVELS:
            name = f"<pulp::x86::{level}>::vectorize::imp::<Impl<{body}<f64>>>"
            text = f"{instruction} %{register}1,%{register}2"
            if (body, level) == drop:
                text = "jmp    1234 <inner>"
            bodies[name] = [text, "ret"]
    return listing(bodies)


def test_a_complete_listing_passes(module) -> None:
    assert module.failures(module.parse_functions(full_listing(module))) == []


def test_a_body_left_at_the_baseline_fails(module) -> None:
    body = module.CHECKS[2][0]
    missing = module.failures(module.parse_functions(full_listing(module, (body, "V4"))))
    assert len(missing) == 1 and body in missing[0] and "V4" in missing[0], missing


def test_the_instruction_must_use_the_level_register(module) -> None:
    body, instruction = module.CHECKS[0]
    text = listing(
        {
            f"<pulp::x86::V4>::vectorize::imp::<Impl<{body}>>": [f"{instruction} %xmm1,%xmm2"],
        }
    )
    missing = module.failures(module.parse_functions(text))
    assert any(body in line and "V4" in line for line in missing), missing


def v3_failures(module, line: str) -> list[str]:
    """What the check says when one V3 body of a passing listing also holds `line`."""
    body, instruction = next(c for c in module.CHECKS if "RowF32<4, 15>" in c[0])
    name = f"<pulp::x86::V3>::vectorize::imp::<Impl<{body}<f64>>>"
    functions = module.parse_functions(full_listing(module))
    assert any(text.startswith(instruction) for _, text in functions[name])
    functions[name] += module.parse_functions(listing({name: [line]}))[name]
    return module.failures(functions)


def test_an_evex_encoding_on_low_registers_fails_a_v3_body(module) -> None:
    # Real objdump 2.42 lines. Without the marker (older objdump), and for an
    # instruction that has no VEX form, only the bytes tell.
    for line in [
        f"{EVEX} \t{{evex}} vmulps %ymm1,%ymm0,%ymm0",
        f"{EVEX} \tvmulps %ymm1,%ymm0,%ymm0",
        "62 f3 6d 28 25 d9 01 \tvpternlogd $0x1,%ymm1,%ymm2,%ymm3",
        "62 b1 7c 28 59 c1 \tvmulps %ymm17,%ymm0,%ymm0",
        "64 67 62 f1 7c 28 59 07 \t{evex} vmulps %fs:(%edi),%ymm0,%ymm0",
        "c5 f8 93 c1 \tkmovw  %k1,%eax",
    ]:
        found = v3_failures(module, line)
        assert len(found) == 1 and "AVX-512" in found[0], (line, found)


def test_the_marker_alone_fails_a_v3_body(module) -> None:
    found = v3_failures(module, "{evex} vmulps %ymm1,%ymm0,%ymm0")
    assert len(found) == 1 and "{evex}" in found[0], found


def test_an_evex_byte_past_the_opcode_is_no_evex_encoding(module) -> None:
    assert v3_failures(module, "c5 fc 59 47 62 \tvmulps 0x62(%rdi),%ymm0,%ymm0") == []
    assert v3_failures(module, "48 c7 c0 62 00 00 00 \tmov    $0x62,%rax") == []


def test_a_listing_without_instruction_bytes_is_rejected(module) -> None:
    try:
        module.parse_functions("0000000000000000 <f>:\n   0:\tvmulps %ymm1,%ymm0,%ymm0")
    except ValueError:
        return
    raise AssertionError("a listing without bytes cannot show the encoding")


def main() -> int:
    module = load_module()
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test(module)
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
