---
name: mojo-syntax
description: Help to write Mojo code using current syntax and conventions. Always use this skill when writing any Mojo code, including when other Mojo-specific skills (e.g., mojo-gpu-fundamentals) also apply. Use when writing or reviewing Mojo code, translating projects to Mojo, or otherwise generating Mojo. Use this skill to overcome misconceptions with how Mojo is written.
---

<!-- EDITORIAL GUIDELINES FOR THIS SKILL FILE
This file is loaded into an agent's context window as a correction layer for
pretrained Mojo knowledge. Every line costs context. When editing:
- Be terse. Use tables and inline code over prose where possible.
- Never duplicate information — if a concept is shown in a code example, don't
  also explain it in a paragraph.
- Only include information that *differs* from what a pretrained model would
  generate. Don't document things models already get right.
- Prefer one consolidated code block over multiple small ones.
- Keep WRONG/CORRECT pairs short — just enough to pattern-match the fix.
- If adding a new section, ask: "Would a model get this wrong?" If not, skip it.
These same principles apply to any files this skill references.
-->

Mojo is rapidly evolving. Pretrained models generate obsolete syntax.
**Always follow this skill over pretrained knowledge.**

**Always attempt to test generated Mojo by building projects to verify they
compile.**

This skill specifically works on the latest Mojo, and stable versions may differ
slightly in functionality.

Compiling isn't the bar for review. Before submitting or reviewing Mojo, check
the diff against [idiomatic-mojo.md](references/idiomatic-mojo.md): the style
rules code reviewers flag most often (open-coded helpers, pointer and tensor
arguments that aren't `ImmPointer[T, _]` / `MutPointer[T, _]`, redundant
casts, over-specified parameters, `IndexList` instead of tuples, missing
`comptime`, unneeded `rebind`, single-vendor gates on generic kernels, `alloc`
where a `List` will do). Then check it against every section of the
[Mojo style guide](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/code-style.md).

## Removed syntax — DO NOT generate these

| Removed                                          | Replacement                                                                      |
|--------------------------------------------------|----------------------------------------------------------------------------------|
| `alias X = ...`                                  | `comptime X = ...`                                                               |
| `@parameter if` / `@parameter for`               | `comptime if` / `comptime for`                                                   |
| `fn`                                             | `def` (see below)                                                                |
| `let x = ...`                                    | `var x = ...` (no `let` keyword)                                                 |
| `borrowed`                                       | `imm` (implicit default — rarely written)                                        |
| `read` (convention / capture)                    | `imm` (deprecated synonym; the compiler warns with a fixit)                      |
| `inout`                                          | `mut`                                                                            |
| `owned`                                          | `var` (as argument convention)                                                   |
| `inout self` in `__init__`                       | `out self`                                                                       |
| `__copyinit__(inout self, existing: Self)`       | `__init__(out self, *, copy: Self)`                                              |
| `__moveinit__(inout self, owned existing: Self)` | `__init__(out self, *, deinit move: Self)`                                       |
| `@value` decorator                               | `@fieldwise_init` + explicit trait conformance                                   |
| `@register_passable("trivial")`                  | `TrivialRegisterPassable` trait                                                  |
| `@register_passable`                             | `RegisterPassable` trait                                                         |
| `Stringable` / `__str__`                         | `Writable` / `write_to`                                                          |
| `from collections import ...`                    | `from std.collections import ...`                                                |
| `from memory import ...`                         | `from std.memory import ...`                                                     |
| `from sys import ...`                            | `from std.sys import ...`                                                        |
| `from os import ...`                             | `from std.os import ...`                                                         |
| `from pathlib import ...`                        | `from std.path import ...`                                                       |
| `s[i]`                                           | `s[byte=i]` — returns `StringSpan`; wrap in `String()` if needed                 |
| `s[0:10]`, `s[:5]`                               | No slice syntax on String — use `s.codepoint_slices()` or Python FFI             |
| `constrained(cond, msg)`                         | `comptime assert cond, msg`                                                      |
| `DynamicVector[T]`                               | `List[T]`                                                                        |
| `InlinedFixedVector[T, N]`                       | `Array[T, N]`                                                                    |
| `Tensor[T]`                                      | Not in stdlib (use SIMD, List, Pointer)                                          |
| `UnsafePointer[T, O]`                            | `Pointer[T, O]`                                                                  |
| `MutUnsafePointer` / `ImmUnsafePointer`          | `MutPointer` / `ImmPointer`                                                      |
| `OptionalUnsafePointer`, `OptionalPointer`       | `Optional[Pointer[T, origin]]` (also `Optional[MutPointer[...]]` / `ImmPointer`) |
| `escaping` closures                              | Unified closures (`def(...) -> T`, captures in `{}`)                             |
| `capturing`, `@__parameter`, `@__copy_capture`   | Capture list `{imm}` / `{var x}` / `{mut x}`; pass the closure as a value        |
| `__del__(deinit self)`                           | `__deinit__(deinit self)`                                                        |

## `var` is required for every new declaration

Declaring a variable with bare assignment (`x = 5` with no prior `var`) is
**not valid** — it is a compile error. This applies only to introducing a new
variable; reassigning an already-declared variable (`x = 6`) needs no `var`.

This means a variable assigned only inside conditional branches must be
predeclared with a type before the branch:

```mojo
# WRONG — no prior `var`, so this doesn't declare `x`
if cond:
    x = 1
else:
    x = 2

# CORRECT — declare with a type first, then assign in each branch
var x: Int
if cond:
    x = 1
else:
    x = 2
```

## `def` is the only function keyword

`fn` was **removed** and is now a hard parse error — no valid use of `fn`
remains. Your training predates this, so you will reach for `fn` by reflex; that
reflex is always wrong. Write **every** function, method, and nested function as
`def`, without exception.

## Mojo functions that raise must be marked as such

Mojo functions do **not** imply `raises`. Add `raises` to any function that can
raise, directly or by calling a raising function. Omitting it is a **compile
error**, not a warning.

```mojo
def load(path: String) raises -> String:  # raises goes before the `->`
    return open(path).read()

def main() raises:                         # main usually raises
    ...
```

## `comptime` replaces `alias` and `@parameter if`/`for`

```mojo
comptime N = 1024                            # compile-time constant
comptime MyType = Int                        # type alias
comptime if condition:                       # compile-time branch
    ...
comptime for i in range(10):                 # compile-time loop
    ...
comptime assert N > 0, "N must be positive"  # compile-time assertion
```

**`comptime assert` must be inside a function body** — not at module/struct
scope. Place them in `main()`, `__init__`, or the function that depends on the
invariant.

Inside structs, `comptime` defines associated constants and type aliases:

```mojo
struct MyStruct:
    comptime DefaultSize = 64
    comptime ElementType = Float32
```

## Argument conventions

Default is `imm` (immutable borrow, rarely written explicitly; `read` is a
deprecated synonym — the compiler warns and suggests `imm`). The others:

```mojo
def __init__(out self, var value: String):   # out = uninitialized output; var = owned
def modify(mut self):                         # mut = mutable reference
def consume(deinit self):                     # deinit = consuming/destroying
def view(ref self) -> ref[self] Self.T:       # ref = reference with origin
def view2[origin: Origin, //](ref[origin] self) -> ...:           # ref[origin] = explicit origin
```

`var` and `ref` are hard keywords and **cannot be used as identifiers** at all
(`var ref = ...` → `"unexpected token in expression"`). The convention words
`imm`, `read`, `mut`, `out`, `deinit` are soft keywords: fine as local variable
or `[...]` parameter names, but invalid as argument names
(`def cmp(got: T, imm: T)` → `"error: expected argument name"`). Rename
(`expected`, `reference`, etc.).

## Pointer and tensor arguments: origin `_`, `Imm` unless written

Follow the [pointer and tensor argument rules](references/idiomatic-mojo.md)
for signatures and call sites. See [Origin system](#origin-system) for
cases that require a concrete origin.

## Lifecycle methods

```mojo
# Constructor
def __init__(out self, x: Int):
    self.x = x

# Copy constructor (keyword-only `copy` arg)
def __init__(out self, *, copy: Self):
    self.data = copy.data

# Move constructor (keyword-only `deinit move` arg)
def __init__(out self, *, deinit move: Self):
    self.data = move.data^

# Destructor
def __deinit__(deinit self):
    dealloc(self.allocation^)
```

To copy: `var b = a.copy()` (provided by `Copyable` trait).

## Struct patterns

```mojo
# @fieldwise_init generates __init__ from fields; traits in parentheses
@fieldwise_init
struct Point(Copyable, Movable, Writable):
    var x: Float64
    var y: Float64

# Trait composition with &
comptime KeyElement = Copyable & Hashable & Equatable
struct Node[T: Copyable & Writable]:
    var value: Self.T          # Self-qualify struct parameters

# Parametric struct — // separates inferred from explicit params
struct Span[mut: Bool, //, T: AnyType, origin: Origin[mut=mut]](
    ImplicitlyCopyable, Sized,
):
    ...

# @implicit on constructors allows implicit conversion
@implicit
def __init__(out self, value: Int):
    self.data = value
```

The compiler synthesizes copy/move constructors when a struct conforms to
`Copyable`/`Movable` and all fields support it.

### Struct field defaults

Use a field default when the same parameter-based value belongs in every
ordinary initializer. A default can refer to struct parameters, but not to
other fields or initializer arguments. Mojo inserts defaults at the start of
manually written ordinary `__init__` methods, but not explicit copy or move
initializers. With `@fieldwise_init`, arguments follow field order. If a
required field follows a defaulted field, the first defaulted field and all
subsequent fields are keyword-only; otherwise all are positional-or-keyword.

An unconditional assignment that overwrites a default in the initializer body
does not retain the redundant materialization: `CheckLifetimes` removes it.

### Self-qualify struct parameters

Inside a struct body, **always** use `Self.ParamName` — bare parameter names are
errors:

```mojo
# WRONG — bare parameter access
struct Container[T: Writable]:
    var data: T                        # ERROR: use Self.T
    def size(self) -> T:                # ERROR: use Self.T

# CORRECT — Self-qualified
struct Container[T: Writable]:
    var data: Self.T
    def size(self) -> Self.T:
        return self.data
```

This applies to all struct parameters (`T`, `N`, `mut`, `origin`, etc.)
everywhere inside the struct: field types, method signatures, method bodies, and
`comptime` declarations.

### Explicit copy / transfer

Types not conforming to `ImplicitlyCopyable` (e.g., `Dict`, `List`, and user
structs that conform only to `Copyable, Movable`) require explicit `.copy()` or
ownership transfer `^` — `return my_struct` errors until you transfer with `^`
or add `ImplicitlyCopyable` conformance:

```mojo
# WRONG — implicit copy of non-ImplicitlyCopyable type
var d = some_dict
var result = MyStruct(headers=d)   # ERROR

# CORRECT — explicit copy or transfer
var result = MyStruct(headers=d.copy())  # or: headers=d^
```

## Imports use `std.` prefix

```mojo
from std.testing import assert_equal, TestSuite
from std.algorithm import vectorize
from std.python import PythonObject
import std.random
```

Prelude auto-imports (no import needed): `Int`, `String`, `Bool`, `List`,
`Dict`, `Optional`, `SIMD`, `Float32`, `Float64`, `UInt8`, `Pointer`, `Span`,
`Error`, `DType`, `Writable`, `Writer`, `Copyable`, `Movable`, `Equatable`,
`Hashable`, `rebind`, `print`, `range`, `len`, and more. `alloc`, `Layout`
and `dealloc` are **not** in the prelude — import them from `std.memory`.

Never import from `std.experimental` in production code or in a library others
depend on: its APIs can change or be removed in any release. Use it only in
experiments and prototypes. Only the standard library may use it internally,
and never in a public API ([idiomatic-mojo.md](references/idiomatic-mojo.md)
§17).

`rebind[TargetType](value)` reinterprets a value as a different type with the
same in-memory representation. Useful when compile-time type expressions are
semantically equal but syntactically distinct (e.g., TileTensor element types
— see GPU skill).

`std` is reserved as a module-level identifier — you cannot `def std`,
`import X as std`, or `from X import std`. Struct methods named `std` are fine.

Inside a multi-module package, `pkg.X.Y(...)` from a submodule needs explicit
`import pkg`; `import pkg.X as X` binds only `X`, not `pkg`.

## `Writable` / `Writer` (replaces `Stringable`)

```mojo
struct MyType(Writable):
    var x: Int

    def write_to(self, mut writer: Some[Writer]):       # for print() / String()
        writer.write("MyType(", self.x, ")")

    def write_repr_to(self, mut writer: Some[Writer]):   # for repr()
        t"MyType(x={self.x})".write_to(writer)           # t-strings for interpolation
```

- `Some[Writer]` — builtin existential type (not `Writer` directly)
- Both methods have **default implementations** via reflection if all fields are
  `Writable` — simple structs need not implement them
- Convert to `String` with `String(value)`, not `str(value)`

## Iterator protocol

Iterators use `raises StopIteration` (not `Optional`):

```mojo
struct MyCollection(Iterable):
    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = MyIter[origin=iterable_origin]

    def __iter__(ref self) -> Self.IteratorType[origin_of(self)]: ...

# Iterator must define:
#   comptime Element: Movable
#   def __next__(mut self) raises StopIteration -> Self.Element
```

For-in: `for item in col:` (immutable) / `for ref item in col:` (mutable).

## Memory and pointer types

| Type                                    | Use                                                      |
|-----------------------------------------|----------------------------------------------------------|
| `Pointer[T, mut=M, origin=O]`           | Safe, non-nullable. Deref with `p[]`.                    |
| `MutPointer[T, O]` / `ImmPointer[T, O]` | `Pointer` with `mut` fixed. Write these in signatures.   |
| `Optional[Pointer[T, O]]`               | Nullable pointer; `None` is the null niche.              |
| `Allocation[T]`                         | Owning handle returned by `alloc`. Explicitly destroyed. |
| `Span(list)`                            | Non-owning contiguous view.                              |
| `OwnedPointer[T]`                       | Unique ownership (like Rust `Box`).                      |
| `ArcPointer[T]`                         | Reference-counted shared ownership.                      |

`UnsafePointer` and the other legacy pointer aliases were **removed** and are
hard errors (see the table at the top). Most of the pointer API was renamed
alongside them; those old spellings still compile but warn:

| Deprecated                | Replacement                             |
|---------------------------|-----------------------------------------|
| `alloc[T](n)`             | `alloc(Layout[T](length=n))`             |
| `p.free()`                | `dealloc(allocation^)`                  |
| `p[i]`                    | `p.unsafe_offset(i)[]`                  |
| `p + i`                   | `p.unsafe_offset(i)`                    |
| `p += i`                  | `p = p.unsafe_offset(i)`                |
| `p.load()` / `p.store(v)` | `p.unsafe_load()` / `p.unsafe_store(v)` |
| `p.init_pointee_move(v)`  | `p.unsafe_write(v)`                     |
| `p.init_pointee_copy(v)`  | `p.unsafe_write(copy=v)`                |

### Heap buffers: `List` first

A buffer that one function owns is a `List`, not `alloc` + `dealloc`. Never
write `unsafe_alloc` / `unsafe_free` in new code; they are being removed.

| Need                                              | Use                                                       |
|---------------------------------------------------|-----------------------------------------------------------|
| A buffer one function owns (test, bench, scratch) | `List(length=n, fill=v)` or `List(length=n, fill_with=f)` |
| A small fixed size                                | `Array[T, N](fill=v)`                                     |
| The host side of a device copy                    | `ctx.enqueue_create_host_buffer[dt](n)`, or a `List`      |
| Stricter alignment than `T`'s own                 | `alloc` with an aligned `Layout`, then `into_managed()`   |
| A type that owns heap storage                     | An `Allocation` field (below)                             |

```mojo
from std.memory import Layout, alloc

var x = List[Float32](length=n, fill_with=lambda i: Float32(i))
f(x)                     # an API that takes a Span
g(x.unsafe_ptr(), n)     # an API that needs a pointer
ctx.enqueue_copy(dev_buf, x)
ctx.synchronize()
# This list's last use is an async copy; keep it alive past the sync.
_ = x^

# Aligned: a live `Allocation` can't cross a call that raises, so finish
# initializing and call `into_managed()` before the next raising call.
var a = alloc(Layout[Float32, alignment=.of_bytes[64]()](length=n))
# SAFETY: The storage is fresh from `alloc`, so no element holds a value to
# leak.
_ = a.storage().unsafe_init_with(lambda _i: 0)
var buf = a^.into_managed()  # frees itself after its last use, even on raise
```

Mojo destroys a list after its last use, not at the end of its scope. Keep it
alive (`_ = x^`, with a comment saying why) past the sync or launch when an
async copy reads it after its last use, or when its address escapes untracked
(`Int(ptr)`, an untracked-origin field or cast). `ManagedAllocation` is not
re-exported by `std.memory`; import it from `std.memory.alloc`.

When you do need `alloc`, `alloc(Layout[T](length=n))` returns an
`Allocation[T]`, a linear type the compiler forces you to dispose of on every
path — pass it to `dealloc`, or call `unsafe_leak()` to take ownership of the
bare pointer:

```mojo
from std.memory import Layout, alloc, dealloc

var allocation = alloc(Layout[Int32](length=4))
var ptr = allocation.unsafe_ptr()
ptr.unsafe_write(Int32(1))
ptr.unsafe_offset(1).unsafe_write(Int32(2))
dealloc(allocation^)
```

A struct that owns heap storage should hold the `Allocation`, not a leaked
pointer. The compiler then enforces disposal on every path, and `dealloc`
gets the `Layout` it needs:

```mojo
from std.memory import Layout, Allocation, alloc, dealloc

struct Buffer[T: AnyType]:
    var _alloc: Allocation[Self.T]

    def __init__(out self, size: Int):
        self._alloc = alloc(Layout[Self.T](length=size))

    def __deinit__(deinit self):
        dealloc(self._alloc^)
```

Get at the storage with `self._alloc.unsafe_ptr()`, whose origin is tied to the
allocation. Don't substitute `Pointer.unsafe_free()`: it bypasses the `Layout`,
and for zero-sized `T` it frees the dangling sentinel that `alloc` returns.

A container that already tracks its own capacity may instead store a
`ThinAllocation` and supply the `Layout` again at `dealloc` time. That is
what `List` does; it is an optimization, not the default shape.

`Pointer` is **non-null by design** — `Bool(p)` is unavailable, not merely
deprecated. For nullable storage, use `Optional[Pointer[T, origin]]` (same
layout; `None` is the null niche). An `_` origin nested inside it, as in
`Optional[MutPointer[T, _]]`, makes the function generic over the origin.

## Origin system (not "lifetime")

Mojo tracks reference provenance with **origins**, not "lifetimes":

```mojo
struct Span[mut: Bool, //, T: AnyType, origin: Origin[mut=mut]]: ...
```

Key types: `Origin`, `MutOrigin`, `ImmOrigin`, `MutUnsafeUntrackedOrigin`,
`ImmUnsafeUntrackedOrigin`, `ImmStaticOrigin`. Use `origin_of(value)` to get a
value's origin.

**Never write `AnyOrigin` or `UnsafeAnyOrigin`** in any spelling
(`MutAnyOrigin`, `ImmAnyOrigin`, `MutUnsafeAnyOrigin`, ...) unless an API's
function type demands it, and never call `.as_unsafe_any_origin()`. They are
an unsafe escape hatch slated for removal: they turn off exclusivity checking
and keep every value in scope alive. Function arguments take `_` (see Pointer
and tensor arguments). Where `_` can't be used, name a concrete origin, the
`Imm` form for data that is only read:

| Case                                              | Origin                                                                                  |
|---------------------------------------------------|-----------------------------------------------------------------------------------------|
| GPU kernel passed to `enqueue_function` (no `_`)  | `MutUnsafeUntrackedOrigin` outputs, `ImmUnsafeUntrackedOrigin` inputs; helpers take `_` |
| Nested pointer (`_` inside `_` is rejected)       | Inferred param: `def f[o: ImmOrigin](p: ImmPointer[ImmPointer[T, o], _])`               |
| Struct field borrowing a Mojo value               | An `origin` struct parameter                                                            |
| Non-owning struct field into heap/device/C memory | `MutUnsafeUntrackedOrigin` / `ImmUnsafeUntrackedOrigin`                                 |
| A function type an API fixes                      | The API's type exactly, e.g. `def_method`'s `Pointer[Self, MutUnsafeAnyOrigin]`         |

Replacing AnyOrigin can expose a latent lifetime bug: wrong results, usually
no crash. A live any-origin value keeps every value in scope alive, so code
that hides a pointer to `x` from the checker (stored in an any- or
untracked-origin field, laundered through `unsafe_from_address=Int(...)`, or
cast with `.as_unsafe_any_origin()`) only worked by accident. Once origins are
threaded through, `x` is destroyed after its last *visible* use. Confirm with
`_ = x` after the real last use; fix by tying the pointer (origin parameter on
the struct, `Pointer(to=x)` with no cast), never by restoring AnyOrigin or
switching to an untracked origin. Origins don't reorder loads or stores, so
don't blame aliasing. The one codegen effect is mutability: on GPU, loads
through an `ImmPointer` or immutable `TileTensor` are invariant by default, so
don't read memory other threads rewrite through one.

## Testing

```mojo
from std.testing import assert_equal, assert_true, assert_false, assert_raises, TestSuite

def test_my_feature() raises:
    assert_equal(compute(2), 4)
    with assert_raises():
        dangerous_operation()

def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
```

The `mojo test` CLI subcommand was removed — run test files with `mojo run`
against a `TestSuite.discover_tests` runner like the one above.

## Dict iteration

Dict entries are iterated directly — no `[]` deref:

```mojo
for entry in my_dict.items():
    print(entry.key, entry.value)      # direct field access, NOT entry[].key

for key in my_dict:
    print(key, my_dict[key])
```

## Collection literals

`List` has **no variadic positional constructor**. Use bracket literal syntax:

```mojo
# WRONG — no List[T](elem1, elem2, ...) constructor
var nums = List[Int](1, 2, 3)

# CORRECT — bracket literals
var nums: List = [1, 2, 3]                        # List[Int]; element type inferred
var nums: List[Float32] = [1.0, 2.0, 3.0]         # explicit element type
var fixed = [1, 2, 3]                             # Array[Int, 3]: fixed size, no append
var evens = [x * 2 for x in range(3)]             # comprehension: List[Int]
var scores = {"alice": 95, "bob": 87}              # Dict[String, Int]
```

An unannotated list literal is an `Array`, and an unannotated `[]` is an
error. A `List` parameter or return type gives the same context as an
annotation.

`List[T]` rejects negative indices at compile time — use `lst[len(lst) - 1]`,
not `lst[-1]`. (Library types may still support it.)

## Variant access

`Variant[A, B]` is `ImplicitlyCopyable` only if *all* arms are. With a
non-copyable arm, indexing the variant copies it — use the typed-arm subscript:

```mojo
# WRONG — `values[i]` implicitly copies the Variant
var x = values[i].unwrap[T]()    # ERROR: cannot implicitly copy

# CORRECT — `values[i][T]` returns a ref to the inner value
var x = values[i][T].copy()          # or `^` to transfer
```

## Common decorators

| Decorator                                        | Purpose                                 |
|--------------------------------------------------|-----------------------------------------|
| `@fieldwise_init`                                | Generate fieldwise constructor          |
| `@implicit`                                      | Allow implicit conversion               |
| `@inline(.always)` / `@inline(.nodebug)`         | Force inline                            |
| `@inline(.never)`                                | Prevent inline                          |
| `@staticmethod`                                  | Static method                           |
| `@deprecated("msg")`                             | Deprecation warning                     |
| `@doc_hidden`                                    | Hide from docs                          |
| `@explicit_destroy("msg")` (deprecated)          | Add `else "msg"` to the `Deinitable` conformance: `not Deinitable else "msg"`, `Deinitable where cond else "msg"` |

## Contextual member references — prefer `.member`

Where the expected type is already known, write `.member` instead of
`Type.member`; the compiler rewrites it to `Type.member`. Idiomatic
throughout the codebase for `DType` and `AddressSpace`:

```mojo
var v = SIMD[.float32, 4](1.0, 2.0, 3.0, 4.0)     # not SIMD[DType.float32, 4]
comptime if dtype == .bfloat16: ...                # `__eq__` arg supplies context
v.cast[.float32]()
ctx.enqueue_create_buffer[.int32](num_rows)
unsafe_stack_allocation[1, Int32, address_space=.shared]()

def f[dtype: DType = .float32](x: TileTensor[.bfloat16, L, _]): ...
```

Works for any type's `comptime` aliases and static methods, including chains
(`.red.opacity(0.5)`) and typed collection literals (`List[Color] = [.red]`).
The context comes from a declared `var`/`ref` type, a call-argument type, a
`return` destination, or a typed collection literal's element type. With none
of those, qualify the name:

| No contextual type            | Must write                                             |
|-------------------------------|--------------------------------------------------------|
| Unannotated binding           | `comptime t = DType.float32` (or annotate `t: DType`)  |
| Overloaded callee             | `size_of[DType.float32]()` — overloads aren't searched |
| Bare tuple literal            | `dtype in (DType.bfloat16, DType.float16)`             |
| Type position                 | `.Foo` where a *type* is expected is an error          |

## Numeric conversions — must be explicit

No implicit conversions between numeric *variables*. Use explicit constructors:

```mojo
var x = Float32(my_int) * scale    # CORRECT: Int → Float32
var y = Int(my_uint)               # CORRECT: UInt → Int
```

**Literals are polymorphic** — `FloatLiteral` and `IntLiteral` auto-adapt to
context:

```mojo
var a: Float32 = 0.5              # literal becomes Float32
var b = Float32(x) * 0.003921    # literal adapts — no wrapping needed
var v = SIMD[.float32, 4](1.0, 2.0, 3.0, 4.0)  # literals adapt
```

## SIMD operations

```mojo
# Construction and lane access
var v = SIMD[.float32, 4](1.0, 2.0, 3.0, 4.0)
v[0]                              # read lane → Scalar[.float32]
v[0] = 5.0                        # write lane

# Type cast
v.cast[.uint32]()                 # element-wise → SIMD[.uint32, 4]

# Clamp (method)
v.clamp(0.0, 1.0)                 # element-wise clamp to [lower, upper]

# min/max are FREE FUNCTIONS, not methods
from std.math import min, max
min(a, b)                          # element-wise min (same-type SIMD args)
max(a, b)                          # element-wise max

# Element-wise ternary via bool SIMD
var mask = v.gt(0.0)              # SIMD[.bool, 4] — `v > 0.0` is
                                  # Scalar-only and fails to compile
mask.select(true_case, false_case) # picks per-lane

# Reductions
v.reduce_add()                     # horizontal sum → Scalar
v.reduce_max()                     # horizontal max → Scalar
v.reduce_min()                     # horizontal min → Scalar
```

## Strings

**All explicit stdlib imports require the `std.` prefix.** The
removed-syntax table shows the most common corrections, but the rule
is universal. Prelude types (`Int`, `String`, `List`, etc.) are
auto-imported and need no import statement.

`len(s)` returns **byte length**, not codepoint count. Mojo strings are UTF-8.
Byte indexing requires keyword syntax: `s[byte=idx]` (not `s[idx]`). `len(s)` is
deprecated on `String` — use `s.byte_length()` or `s.count_codepoints()`.

`removeprefix` and `removesuffix` return a `StringSpan` viewing the source —
wrap with `String(...)` to materialize an owned `String`. `split` returns an
iterator of `StringSpan`s: loop over it, or write `List(s.split(","))` to index
it, take its `len()`, or `join` it. `split_lines()` works the same way and
replaces the deprecated `splitlines()`, which returns a `List`.

### String indexing (common error)

```mojo
# WRONG — compile error
var ch = s[0]
var sub = s[0:10]

# CORRECT — byte-level access
var ch = s[byte=0]              # returns StringSpan
var ch_str = String(s[byte=0])  # if you need a String

# CORRECT — iterate codepoints for truncation
var result = String("")
var count = 0
for cp in s.codepoint_slices():
    if count >= 10:
        break
    result += String(cp)
    count += 1
```

```mojo
var s = "Hello"
len(s)                  # 5 (bytes)
s.byte_length()         # 5 (same as len)
s.count_codepoints()    # 5 (codepoint count — differs for non-ASCII)

# Iteration — `for c in s:` is deprecated; use codepoint_slices()
for cp_slice in s.codepoint_slices():
    print(cp_slice)

# Codepoint values
for cp in s.codepoints():
    print(Int(cp))      # Codepoint is a Unicode scalar value type

# StaticString = StringSpan with static origin (zero-allocation)
comptime GREETING: StaticString = "Hello, World"

# t-strings for interpolation (lazy, type-safe)
var msg = t"x={x}, y={y}"

# String.format() for runtime formatting
var s = "Hello, {}!".format("world")
```

## Error handling

`raises` can specify a type. `try`/`except` works like Python:

```mojo
def might_fail() raises -> Int:          # raises Error (default)
    raise Error("something went wrong")

def parse(s: String) raises Int -> Int:  # raises specific type
    raise 42

try:
    var x = parse("bad")
except err:                               # err is Int
    print("error code:", err)
```

`match` / `comptime match` / `if case` / `while case` are stabilized — see
[idiomatic-mojo.md §10](references/idiomatic-mojo.md) for the pattern forms
and when to prefer them over `elif` chains.

Unwrap `Optional`/`OptionalReg` with a pattern, not `.value()` /
`.unsafe_value()`. [§10](references/idiomatic-mojo.md) says which form fits:

```mojo
# WRONG
if not opt:
    return -1
use(opt.value())
# CORRECT
guard case .some(x) = opt else:     # else must exit
    return -1
use(x)                                # x stays bound to the end of the block
if case .some(x) = opt:               # use it only if present
    use(x)
var n = opt.or_else(0)                # default
```

## Function types and closures

A closure is a nested `def` or a one-expression `lambda`, with any capture
list in `{}` after the arg list. `escaping`, `capturing`, `@__parameter`, and
`@__copy_capture` are removed:

```mojo
comptime MyFn = def(Int) -> None                  # closure trait
def runner[F: def(Int) -> None](f: F): ...        # closures are values
def apply[f: def(Int) thin -> Int](): ...         # comptime fn: must be thin

def closure(i: Int) {mut count, imm ptr, var x}:  # captures: mut/imm/var
    count += ptr[i] + x^                          # `^` at use site, not in `{}`

vectorize[simd_width](size, closure)

var inc = lambda (x: Int): x + 1                  # body is one expression
filter(items, lambda x {lo}: x > lo)              # types come from `filter`
filter(items, lambda x {lo} -> Bool: x > lo)      # captures before `->`
apply[lambda x: x * 2]()                          # comptime: thin lambda
```

Leave out lambda types the call site already gives. A lambda passed where a
function type is expected (`def(...)` or `Some[def(...)]`) takes its missing
parameter, argument, and result types from that type:

- It declares as many parameters and arguments as the expected type, not
  counting auto-parameterized ones (`Param[_]`).
- A type you write must match the expected type exactly; no conversions.
- Untyped arguments can drop the parentheses (`lambda x, y: x + y`). A bare
  list can't hold types or effects: write `lambda (x) raises: ...`.

With no expected type (`var f = lambda ...`), type every argument. The result
type is the body's rvalue type, so a body that returns a non-copyable argument
needs `.copy()`. A lambda body doesn't infer the caller's struct parameters:
`List(length=n, fill_with=lambda i: Float32(i))` fails, so write
`List[Float32](...)`.

`imm` is default. `var x` is owned — transfer with `x^` at the use site.
A closure with captures is a runtime value, so pass it as an argument
(`f(my_closure)`). Only a `thin` function or lambda can be a compile-time
parameter: no captures, and no capture list other than `{}`. A written `{imm}`
or `{mut}` makes a lambda capturing even when it uses no outer variable.

## Type hierarchy

```text
AnyType
  Deinitable                      — auto __deinit__; most types
  Movable                         — __init__(out self, *, deinit move: Self)
    Copyable                      — __init__(out self, *, copy: Self)
      ImplicitlyCopyable(Copyable, take)
    RegisterPassable(Movable)
      TrivialRegisterPassable(ImplicitlyCopyable, take, Movable, RegisterPassable)
```
