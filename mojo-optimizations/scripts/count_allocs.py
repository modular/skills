#!/usr/bin/env python3
"""Count the heap allocations of a Mojo program, and the lines they come from.

    pixi run python3 count_allocs.py prog.mojo -I src [-- program args]

Only what runs between `alloc_mark(1)` and `alloc_mark(0)` counts:

    from std.ffi import external_call
    def alloc_mark(on: Int32): external_call["alloc_mark", NoneType](on)

Linux only. Needs `mojo`, `cc` and `addr2line` in the PATH.
"""

import collections
import os
import subprocess
import sys
import tempfile
from pathlib import Path

COUNTER = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <stdio.h>
static int counting;
void alloc_mark(int on) { counting = on; }
void *KGEN_CompilerRT_AlignedAlloc(size_t alignment, size_t size) {
  static void *(*next)(size_t, size_t);
  if (!next) next = dlsym(RTLD_NEXT, "KGEN_CompilerRT_AlignedAlloc");
  if (counting) {
    void *frames[20];
    int depth = backtrace(frames, 20);
    fprintf(stderr, "ALLOC %zu", size);
    for (int i = 1; i < depth; i++) {
      Dl_info info;
      if (dladdr(frames[i], &info) && info.dli_fbase)
        fprintf(stderr, " %lx",
                (long)((char *)frames[i] - (char *)info.dli_fbase) - 1);
    }
    fputc('\n', stderr);
  }
  return next(alignment, size);
}
"""


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    split = args.index("--") if "--" in args else len(args)
    build, program = args[:split], args[split + 1:]
    with tempfile.TemporaryDirectory() as out:
        Path(out, "counter.c").write_text(COUNTER)
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", f"{out}/counter.c", "-ldl",
                        "-o", f"{out}/liballocs.so"], check=True)
        subprocess.run(["mojo", "build", "-g1", *build, "-Xlinker", f"-L{out}",
                        "-Xlinker", "-lallocs", "-o", f"{out}/prog"], check=True)
        env = dict(os.environ, LD_LIBRARY_PATH=out, LD_PRELOAD=f"{out}/liballocs.so")
        stderr = subprocess.run([f"{out}/prog", *program], env=env, check=True, text=True,
                                stderr=subprocess.PIPE).stderr
        allocs = [line.split()[1:] for line in stderr.splitlines() if line.startswith("ALLOC ")]
        addresses = sorted({a for _, *stack in allocs for a in stack})
        found = subprocess.run(["addr2line", "-i", "-a", "-e", f"{out}/prog"], check=True,
                               input="\n".join(addresses), capture_output=True, text=True).stdout
    lines = {}
    for line in found.splitlines():
        if line.startswith("0x"):
            current = lines[f"{int(line, 16):x}"] = []
        elif not line.startswith("?") and "stdlib/std/" not in line:
            current.append("/".join(line.split(" (")[0].split("/")[-2:]))
    origins, sizes = collections.Counter(), collections.Counter()
    for size, *stack in allocs:
        origin = " < ".join([line for a in stack for line in lines.get(a, [])][:4])
        origins[origin] += 1
        sizes[origin] += int(size)
    print(f"{len(allocs)} allocations, {sum(sizes.values())} bytes")
    for origin, count in origins.most_common():
        print(f"{count:6} {sizes[origin]:9} bytes  {origin}")


if __name__ == "__main__":
    main()
