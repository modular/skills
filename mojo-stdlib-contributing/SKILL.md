---
name: mojo-stdlib-contributing
description: Patterns and pitfalls for contributing to the Mojo standard library. Use when modifying code under Mojo/stdlib/, writing tests or benchmarks for stdlib, or preparing PRs to the modular/modular repository. Distilled from 30+ reviewed PRs.
---

<!-- EDITORIAL GUIDELINES FOR THIS SKILL FILE
This file is loaded into an agent's context window as a correction layer for
pretrained contribution knowledge. Every line costs context. When editing:
- Be terse. Use tables and inline code over prose where possible.
- Never duplicate information from the mojo-syntax skill.
- Only include information that *differs* from what a pretrained model would
  generate. Don't document things models already get right.
- Prefer one consolidated code block over multiple small ones.
- If adding a new section, ask: "Would a model get this wrong?" If not, skip it.
These same principles apply to any files this skill references.
-->

Contributing to the Mojo stdlib has non-obvious patterns that differ from
typical open-source projects. **Always follow this skill to avoid common
rejection reasons.**

**Read before contributing:** `Mojo/CONTRIBUTING.md` (accepted/avoided changes,
proposal process), `Mojo/docs/contributing/stdlib/stdlib-development.md`
(building, testing), `Mojo/docs/contributing/stdlib/code-style.md` (coding
standards), `Mojo/stdlib/REVIEW.md` (what maintainers flag), and
`AI_TOOL_POLICY.md` (labeling, human-in-the-loop requirements).

## Process

- **New APIs require a GitHub issue first.** Do not implement new methods on
  existing types without prior consensus. Open the issue, then create a draft PR
  linking it.
- **Keep PRs focused.** One logical change per PR. Benchmark utilities and their
  usage belong in separate PRs.
- **Always create draft PRs.** Never mark as ready yourself. Ask the human to
  review the diff, description, and benchmarks before requesting maintainer
  review.
- **No changelog entries for internal changes.** Only user-facing behavior
  changes belong in the changelog.

## PR title and description

Lengths come from accepted stdlib PRs with no declared AI help on the current
template, and match Modular's own stdlib commits (median body: 54 words). PRs
that declare AI help run about 1.5 times longer.

**The contributor owns this text.** `AI_TOOL_POLICY.md` asks contributors to
write PR descriptions themselves (AI for translation or copy-editing is fine).
Hand yours over as a draft to rewrite, and include no claim the contributor
couldn't defend in review.

| Part | Length | Content |
|---|---|---|
| Title | About 57 characters, rarely over 77 | `[stdlib] ` + imperative verb + the symbol and the symptom: ``Reject a double sign such as '+-1' in atof``. Not "Fix bug in atof" |
| `## Commit message` | One paragraph, 45-90 words | Wrong behavior with a concrete input and output, its cause, what the code does now, then any other behavior that changes. It becomes the commit body |
| `## For reviewers` | 20-50 words, often 1-3 bullets | Only what the diff can't show: that the test fails without the fix, how you checked a formula, a benchmark table, an open question |

Model to copy (#8147, merged unchanged):

```text
With an empty `old`, `replace` inserted `new` before each codepoint but not
after the last one, so `"ab".replace("", "-")` returned `-a-b` instead of
`-a-b-`, and `"".replace("", "-")` returned an empty string instead of `-`.
`_interleave` now appends `new` once more after the loop, which matches
Python's `str.replace`.
```

What maintainers send back:

- **No reason given.** "Why, not just what" is the most common request, even
  for one-line and no-functional-change PRs (#4460, #4165, #4671).
- **Text that doesn't match the diff**, such as claiming five operations when
  two changed (#6247). Reread the description after every push.
- **A missing `Fixes #N`** (#6172) or an unmentioned side change (#3348).

Leave out of the commit message: headings, bullets, file lists, the title again,
test descriptions, rejected approaches, and how the change was developed. For
an optimization, state the gain and **where it gets slower** in the commit
message, with the full table under "For reviewers".

## Assertion semantics

The default `ASSERT_MODE` is `"safe"` (from `get_defined_string["ASSERT",
"safe"]()`).

| Form | Runs by default (`"safe"`) | Runs with `-D ASSERT=all` |
|---|---|---|
| `debug_assert[assert_mode="safe"](...)` | Yes | Yes |
| `debug_assert(...)` / `assert cond, msg` | No | Yes |

**Do NOT downgrade `debug_assert[assert_mode="safe"]`.** These are intentional
safety invariants, not performance bugs.

## Optimizations

**Every optimization PR must include both IR evidence and benchmark results.**

Use `std.compile.compile_info` to compare generated IR before and after your
change:

```mojo
from std.compile import compile_info

def my_function(x: SIMD[DType.float32, 4]) -> SIMD[DType.float32, 4]:
    return x + x

# Inspect optimized LLVM IR ("llvm" for unoptimized, "asm" for assembly)
comptime info = compile_info[my_function, emission_kind="llvm-opt"]()
print(info)

# Pattern-match on IR content
assert "fadd" in compile_info[my_function, emission_kind="llvm-opt"]()
```

**Workflow:** save IR before your change, apply change, compare. If IR is
identical, the optimization is a no-op. Do not submit. If IR differs, run
benchmarks to confirm measurable improvement.

- **Do not add manual fast paths that LLVM already optimizes.** E.g., `1 if b <
  128 else _utf8_first_byte_sequence_length(b)` produces identical IR to just
  calling the function.
- **Verify alignment claims with benchmarks.** Cache-line alignment requires
  evidence.
- **Include before/after benchmark numbers in the PR description.**

## Code design

- **Search before writing.** Before adding a helper or algorithm, grep the
  module and `std/` for one that already computes the same thing, including
  private `_*_impl` helpers and their docstrings. Search by what it computes
  and by the names it goes by elsewhere (`scalbn`/`ldexp`/`scalb`,
  `memchr`/`find`, `popcount`/`count`, the libm or musl name). Example:
  `_scalbn_impl` already ported musl's `scalbn`, and a PR fixing `ldexp`
  re-implemented it instead of calling it.
- **Reuse existing stdlib primitives.** Use `_memchr`/`_memchr_impl`, `clamp`,
  `_scalbn_impl`, etc. rather than reimplementing. If a new algorithm is
  better, update the existing primitive.
- **Implement fast paths on `Span`**, not `List`. Then delegate upward.
- **Generalize type constraints.** Use trait conformance (e.g.
  `TrivialRegisterPassable`) rather than hard-coding a single type.
- **Use move semantics (`^`)**, not `.copy()`. Use `uninit_copy_n`,
  `uninit_move_n`, `destroy_n` for bulk operations.
- **Question two-pass patterns.** A "collect then delete" approach may be slower
  than single-pass. Benchmark to confirm.

## Benchmarks

```mojo
# CORRECT
def bench_something(mut b: Bencher) raises:
    var data = setup_data()  # setup outside hot loop

    @inline(.always)
    def call_fn() {imm}:
        var result = black_box(data).some_operation(black_box(arg))
        keep(result)

    b.iter(call_fn)
```

- **Always `black_box()` inputs and `keep()` results.** Otherwise the compiler
  may optimize away the benchmark.
- **Setup goes outside `call_fn`.** Use `iter_with_setup` for destructive
  benchmarks. Setup must not raise.
- **Data must match the described scenario.** If the docstring says "element in
  the middle", verify it.
- **Provide benchmarks for performance PRs**, covering both small and large
  inputs.

## Testing

- **Add unicode test cases** for any string/byte operation.
- **Cover both hit and miss paths** in search/contains tests.
- **Add edge cases:** `start > end`, out-of-bounds indices, empty input,
  exact-width.
- **Tests for `Writable` must use `check_write_to`**, not `String(x)` or
  `repr(x)`.
- **Commit the checks you ran by hand.** If the PR body says "checked that X
  still works", that check belongs in a test.
- **Test the code the PR adds or rewrites, not what was already there.**
  Maintainers ask to remove or split out the rest. What they do themselves:

| Change | Tests in the PR |
| --- | --- |
| Bug fix | The failing case, unless CI can't run it (GPU, atomics) |
| New API | Its own behavior, not that of the types it uses |
| Optimization, new branches or raw memory | Results at each size threshold |
| Optimization, same logic made cheaper | None |
| Rename or refactor | Adapt the existing ones |

  Threshold tests stay even if they pass on `main` (`ef7f0345f7`,
  `1e6fdeeb35`). "Same logic" is calling an existing primitive, inlining or
  dropping a copy (`22d921dfa4`, `b6fbb55712`).
- **Coverage of code the PR doesn't touch goes in its own PR**, including hand
  checks.
- **Extend the existing test function** if the method already has one.

## SIMD / memory safety

- **Validate pointer arithmetic** before low-level memory access. Clamp `[start,
  end]` into `[0, len]` before `memcmp`.
- **Check for negative `pos_in_block`** in reverse SIMD scans with
  `count_leading_zeros`.
- **Verify `vectorized_end`** accounts for full SIMD block width to prevent OOB
  reads.
- **SIMD test comments must be platform-agnostic.** Write "exercises both SIMD
  path and scalar tail" instead of assuming 64-byte width.

## Writable trait (stdlib-specific additions to mojo-syntax)

The `mojo-syntax` skill covers basic `Writable` patterns. Additional
stdlib-contributing rules:

- **`write_to` and `write_repr_to` must not allocate.** No `repr()`,
  `String(x)`, or heap-allocating calls inside these methods.
- **Use `FormatStruct`** from `format._utils` for consistent repr formatting of
  structured types.
- **Native `enum`: no fallback arm.** A `match` over every case is
  exhaustive; a trailing `case _` warns as unreachable, and CI builds with
  `-Werror`. See `mojo-syntax` (`references/idiomatic-mojo.md`, pattern
  matching) for the rules.

## Converting a struct to `enum`

An `enum` gets `Equatable`, `Hashable`, `ImplicitlyCopyable` and
`TrivialRegisterPassable` whether or not it lists them; only `Writable` is
opt-in, and its synthesized output is `Type.case`. So a conversion adds public
conformances: list them in the changelog and PR body. Removing the backing
field breaks every reader of it, so grep the whole repo (`max/` included).
