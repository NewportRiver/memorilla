# Blood Compiler Qualification

## Pinned compiler

- Blood `0.0.26`
- Commit: `be87d287`
- Store vintage: `33f2e756`
- Seed archive: `/data/data/com.termux/files/home/blood-seed/seed.tgz`

## Runtime qualification

Direct Bionic execution: BLOCKED. The seed ELF has PT_TLS alignment 16; Android Bionic requires 64 for this AArch64 executable.

Debian/proot compiler execution: PASS. `proot-distro login debian -- bash -lc` ran the seed and reported the pinned version.

Native Blood program compile/run in Debian/proot: PASS. `hello.blood` printed `Hello, Blood!` after setting `BLOOD_CC` to a wrapper using Termux Clang with `--target=aarch64-linux-gnu --sysroot=/`.

## Linker correction

Without the wrapper, linking failed on missing `Scrt1.o`, `crti.o`, `crtbeginS.o`, `libm`, `libdl`, `libgcc`, `libc`, `crtendS.o`, and `crtn.o`. The wrapper made the Debian AArch64 CRT and libraries visible.

## Remaining gate

Rebuild or otherwise correct the compiler seed so the compiler itself starts under Bionic, then execute a Blood-produced binary directly under Bionic. No direct-Bionic claim is made here.
