# CORE-MATH's exp and tanh

Correctly rounded `exp` and `tanh` for binary64, from the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/, MIT licence: LICENSE here, and the
copyright notices at the top of each file). `fit_math::exp` and
`fit_math::tanh` (src/fit_math.hpp) call them, so that every platform
computes the page model with the same bits: a correctly rounded result is
the one nearest the exact value, whatever library or processor computes it.
They replace the program's own double-double implementations, forty to
fifty times slower, which give the same bits on every argument tried at
random but round a few of the hardest arguments (within about 2^-100 of
half-way between two doubles) one unit the wrong way: tests/consistent_fit_math.cpp
keeps them as the reference for random arguments and the edges of both, and
checks CORE-MATH's on the hardest against values from 130-digit arithmetic.

Origin: https://gitlab.inria.fr/core-math/core-math at commit
7ebab73913c5a33a25402ee51c96ec06b3a18095.

| File here | Upstream file |
|---|---|
| exp.c | src/binary64/exp/exp.c (patched, below) |
| tanh.c | src/binary64/tanh/tanh.c (patched, below) |
| LICENSE | LICENSE (unchanged) |

Our patches:

- tanh.c: twice, `~0ul` as a 52-bit mask (`~0ul >> 12`), which is a 20-bit
  mask where `unsigned long` has 32 bits (Windows), becomes `~(u64)0`, as
  exp.c writes it. The other `l` suffixes (`(1<<27)-1l`) give the same
  64-bit mask on either width, by sign extension.
- exp.c: `__builtin_roundeven` rounds to the nearest integer, ties to even,
  with one instruction on ARM64 and on x86 with SSE4.1; on other x86
  processors (the Windows programs' baseline) the compiler calls the C
  library's `roundeven`, which MinGW-w64's lacks. There exp.c now uses its
  own portable `roundeven_finite` (round, then ties to even), as it does
  where the builtin is missing: the condition choosing the builtin requires
  `__SSE4_1__` on x86. Both give the same integer; for -1/2 the portable one
  gives +0 where the builtin gives -0, which changes nothing exp.c computes
  from it.

The two files are compiled as C, with the compiler's defaults otherwise but
without contraction of separate operations into fused multiply-adds
(`-ffp-contract=off`; CMakeLists.txt, target `dewarper_core_math`): CORE-MATH
is correctly rounded with or without contraction, if it is used everywhere
or nowhere, and so every platform performs the same operations. Where the
processor has no fused multiply-add (x86-64 without FMA3), `__builtin_fma` is
the C library's `fma`, which the page model already relies on
(`fit_math::hypot`).
