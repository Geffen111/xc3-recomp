# Building from source

Windows 10 or later, an x86-64 CPU with AVX2 (`tools/build_game.py --cpu v2` builds for SSE4.2 CPUs without it), and a GPU with Vulkan 1.3 and `VK_EXT_external_memory_host`. Allow about
60 GB for the work folder. Extraction wants about 55 GB free while it runs and keeps about 35 GB afterwards.

Players who only want to play can use the [installer](installer.md) instead: it builds the game on their machine
without this toolchain.

## Toolchain

Versions are the ones the build was verified with; newer patch releases are fine.

| Tool | Version | Install | Used for |
|---|---|---|---|
| MSYS2 UCRT64 | clang/lld 23.1.3 | msys2.org installer to `C:\msys64`, packages below | compiling the generated C and the runtime |
| Visual Studio Build Tools | 2026, C++ workload, Windows SDK 10.0.26100 | winget `Microsoft.VisualStudio.BuildTools` with `--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended` | the linker .NET NativeAOT calls |
| .NET SDK | 10.0 | winget `Microsoft.DotNet.SDK.10` | the shader translator (`xc3_xlate.exe`) |
| Vulkan SDK | 1.4.363 | winget `KhronosGroup.VulkanSDK` | validation layers, `vulkaninfo` |
| uv | 0.13 | standalone installer from astral.sh | the two Python environments |
| hactool | 1.4.0 @ `1d64a83` | `.venv\Scripts\python tools\build_hactool.py`, see below | NCA and update extraction |

MSYS2 packages, after `pacman -Syuu` (run it twice; the first pass updates the core and exits):

```sh
pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-{clang,lld,ninja,gcc,make,pkgconf,sdl3,opus,libvpx,zstd,vulkan-devel,\
vulkan-memory-allocator,vulkan-validation-layers,shaderc,spirv-tools} base-devel git unzip
```

`ffmpeg` from MSYS2 is a GPLv3 build and is never linked; the movies go through libvpx.

PATH:

- Add `C:\Program Files (x86)\Microsoft Visual Studio\Installer` to the user PATH: NativeAOT needs `vswhere.exe`, or
  the publish fails at the link step (MSB3073).
- Another `cmake` or `ninja` earlier on PATH (a 32-bit winlibs MinGW, for example) is picked up by accident. The build
  scripts call Ninja from `C:\msys64\ucrt64\bin` themselves; from a shell, put `C:\msys64\ucrt64\bin` first.

### hactool

`tools/build_hactool.py` fetches SciresM/hactool at `1d64a83` into `toolchain\src\hactool`, applies the two patches in
`tools/hactool/` and builds a static `toolchain\hactool\hactool.exe` with MSYS2 UCRT64 gcc (a few seconds):

- `portable.patch`: the parts of MacNativeGames' `build_hactool()` that run on Windows, the `MNG_TITLE_KEYS` variable and
  the two BKTR fixes in `nca.c` for the subsection table padding and the subsection layout of newer cumulative updates;
- `unicode.patch`: a manifest with `<activeCodePage>UTF-8</activeCodePage>`, so paths under a non-ASCII user profile
  reach it intact.

hactool reads `-k <prod.keys>`; MSYS2 shells set `HOME`, which hides its default key location, so pass `-k` there.

## Build

From the repository root, in PowerShell, with `C:\msys64\ucrt64\bin` first on PATH. The supported game is the base
game 1.0.0 (title id `010074F013262000`) with update 2.2.1 (`010074F013262800`, v720896). The build tools call this
version `upd`: its files go to `build\extracted\upd`, `generated\upd` and `build\upd`. The expected hashes are
`tools/data/expected-xc3-1.0.0.json` and `tools/data/expected-xc3-2.2.1.json`.

`tools\extract.py`, the `v0`/`v112`/`v121`/`v143` version names and `tools/data/expected-v*.json` are left over from
XCX Recomp, the project this one was forked from. Run on an XC3 dump, `extract.py` stops with "Base game is not XC3
1.0.0", because it checks against XCX's hashes. Use `tools\extract_xc3.py` (step 3) instead.

1. Python environments (once). `.venv` runs the lifter and the build; `.venv-py314` runs the extraction scripts, which
   need the stdlib `compression.zstd` of Python 3.14:

   ```powershell
   uv venv --python 3.12 .venv
   uv pip install --python .venv/Scripts/python.exe -r tools/requirements.txt
   uv venv --python 3.14 .venv-py314
   uv pip install --python .venv-py314/Scripts/python.exe -r tools/requirements-py314.txt
   ```

2. hactool (once; no game files), see [hactool](#hactool) above:

   ```powershell
   .venv\Scripts\python tools\build_hactool.py
   ```

3. Extract and verify. This writes `build\extracted\v0\exefs` (1.0.0), and `build\extracted\upd\exefs` with the merged
   base and update RomFS in `build\extracted\upd\romfs`. Each `--dlc` file goes to `build\extracted\upd\aoc\<index>`.
   Every hash is checked; a mismatch stops the run. Allow about 55 GB free while it runs:

   ```powershell
   .venv-py314\Scripts\python tools\extract_xc3.py --base <base.nsp> --update <update-2.2.1.nsp> --keys <prod.keys> [--dlc <dlc.nsp> ...]
   ```

   It takes the paths as arguments and does not read `config.local.toml`.

4. Shader translator (once; no game files). It needs the .NET SDK and the Visual Studio Build Tools (NativeAOT links
   with them). This publishes `build\xlate\xc3_xlate.exe`:

   ```powershell
   .venv\Scripts\python tools\build_xlate.py
   ```

5. Lift the modules to C with the 2.2.1 patch sets, then compile and link `build\upd\xc3.exe`:

   ```powershell
   .venv\Scripts\python recomp\gen.py --exefs build\extracted\upd\exefs --out generated\upd --patches recomp\patches-upd.txt
   .venv\Scripts\python tools\build_game.py --version upd --expected tools\data\expected-xc3-2.2.1.json
   ```

   `--expected` is required: without it `build_game.py` looks for XCX's hash file of the version and fails. Lifting
   takes about 40 s, a clean compile about 140 s on 12 threads; later builds recompile only what changed. The link copies
   `SDL3.dll`, `libiconv-2.dll` and `libopus-0.dll` next to the exe.

6. Copy the translator next to the exe, then prepare the shaders (once per build folder and translator):

   ```powershell
   Copy-Item build\xlate\xc3_xlate.exe, build\xlate\xc3_xlate.id build\upd
   .venv-py314\Scripts\python tools\prepare_shaders.py build\upd
   ```

   This translates every shader the game ships (about 43,000 variants) and builds them into the GPU driver's cache,
   about 5 minutes. Without it the first launch compiles shaders and pipelines during play and stutters until the
   caches fill. The step also appends the shipped pipeline list (`tools/data/pipeline-keys-xc3-2.2.1.bin.gz`, recorded
   by map-jump tours, [controls.md](controls.md)) to the build's `pipeline-keys.bin`, so the first start builds those
   pipelines at boot and first visits do not stop for them.
   The AMD driver keeps its pipeline cache per exe path and holds a limited amount: preparing another build folder can
   evict this one's. `xc3.exe --warm-shaders` rebuilds it from the shader cache.

7. Run. Keep the window in the foreground; an unfocused window stalls the game.

   ```powershell
   build\upd\xc3.exe
   ```

Settings live in `xc3.ini` next to `xc3.exe` ([xc3.ini.example](../xc3.ini.example) lists them). Saves go to
`build\profile-upd` (`build_game.py --profile` changes it).

### Portable folder

`tools\package_build.py` is still XCX's: it expects `build\<version>\romfs-patches` (from XCX's
`make_romfs_patches.py`) and `build\extracted\firmware\shared-fonts`, which the XC3 steps above do not write, so it
does not package an XC3 build yet. To play on another machine, use the [installer](installer.md), which builds the game
there.

## Linux (in progress)

The runtime builds and runs on x86-64 Linux with a window, input and menu on SDL3 (`*_sdl.c`) in place of the Win32
files (`*_win.c`); `runtime/platform/linux.c` implements `platform.h`. Status: the Linux release
(`tools/make_release_linux.py`, built in WSL Ubuntu 24.04) installs 2.2.1 with all four add-on packs, and the game boots
past the title screen on Mesa's llvmpipe in WSL. Not yet run on a Linux GPU or on the Steam Deck itself.

Requirements:

- Linux 6.7 or later: the write watch uses userfaultfd write protection with `PAGEMAP_SCAN`. SteamOS 3.8 qualifies.
- A Vulkan 1.3 driver with `VK_EXT_external_memory_host` (RADV, NVIDIA).
- Packages on Arch:

  ```sh
  pacman -S --needed clang lld ninja make sdl3 opus libvpx zstd vulkan-headers vulkan-icd-loader \
      vulkan-validation-layers shaderc spirv-tools dotnet-sdk uv git
  ```

  Vulkan Memory Allocator is a single header (AUR `vulkan-memory-allocator`). Without it, `build_game.py` fetches the
  version the Windows release pins (3.4.0) into `toolchain/vma/` on first use and checks its hash.

The steps are the Windows ones with POSIX paths: `.venv/bin/python` in place of `.venv\Scripts\python`, and `xc3` in
place of `xc3.exe`. `build_game.py` takes clang, lld and Ninja from PATH (or the ones in `<dir>/bin` with
`--toolchain <dir>`) and links against the system libraries, with `libstdc++` static and an `$ORIGIN` rpath;
`build_hactool.py` builds `hactool` with make. `tools/prepare_shaders.py` reads the shader list from
`refs/MacNativeGames` at `origin/HEAD`, which must be the pinned commit with its history (the list format changed later).

Memory: on Windows the GPU imports guest memory and `GetWriteWatch` tracks the CPU's writes to it. On Linux,
re-protecting imported memory invalidates the driver's userptr buffer on every submit (about 1.3 ms per 16 MiB on
amdgpu), and importing pins the pages, which drops their write protection. Each CPU-visible pool therefore gets a
host-visible copy (shadow storage, `runtime/vk_memory.c`): the pages the CPU wrote go in before each submit, and the GPU's
writes come back at its fence. In play that costs about 0.2 ms a frame and doubles the memory of those pools (about
1.1 GB). `XC3_SHADOW=1` turns it on under Windows too. The Steam Deck's RADV has `VK_EXT_external_memory_host` as
well: the shadow copies are chosen for the measured cost above, not for a missing extension.

The Deck's GPU (Van Gogh) has no native ASTC, so its textures go through the compute decoder (`runtime/vk_astc.c`,
`XC3_ASTC`) as on desktop AMD GPUs without it; frame times measured there include it.

## Checks

Before a commit:

- `python tools/check_content.py --staged`: nothing game-derived is staged. CI runs the same check;
  `git config core.hooksPath .githooks` runs it before each local commit and refuses pushes to `master` or `main`.
- `build\upd\xc3.exe --selftest`: layout, dispatch table and host-function registry, without game files.

The lifter (`recomp/`) and the CPU headers (`runtime/cpu.h`, `runtime/simd.h`) are checked against Unicorn. Every lifter
change passes these, all run with `.venv`:

| Test | Checks | Game files |
|---|---|---|
| `tests\diff\lift.py` | instructions sampled from the extracted modules; `--coverage` lists every word the lifter rejects or traps | yes |
| `tests\diff\simd.py` | the whole FP/SIMD encoding space | no |
| `tests\diff\atomic.py` | exclusive load/store sequences and ARMv8.1 atomics | no |
| `tests\diff\func.py` | whole functions as the generator emits them, loops, jump tables and calls included (calls go to a stub that checks the registers at the call) | yes |
| `tests\flags_check.py` | the function-local flag helpers of `runtime\cpu.h` against its packed ones | no |
| `tests\excl_mt.py` | the exclusive monitor helpers under contention and ABA, on several threads | no |
| `tests\jumptables_check.py --exefs build\extracted\upd\exefs` | `recomp/jumptables.py` against a Unicorn oracle; must report 0 disagreements (its default `--exefs` is XCX's `v121`) | yes |

Known failures with 2.2.1, so a change is judged against them rather than against a clean run:

- `tests\excl_mt.py` (on master): the three ABA cases (32, 64 and 128 bits). The monitor helpers in `runtime\cpu.h`
  compare values with a compare-and-swap, so a store exclusive cannot see another thread change the value and change
  it back. The contention cases pass.
- `tests\jumptables_check.py` (on master; the lifter is unchanged by the open PRs): 3 disagreements, one at main
  `br 1fc1a0` and two at sdk `br 494c9c` and `br 494cf8`.
- `--probe-loader` (7 failures: XCX's import tables and relocations), `--probe-services` (179: overrides of functions
  XC3 does not import) and `--probe-nvn` (1: "4 op kinds were not recorded"), seen on master with eighteen open PRs
  merged.

Runtime probes, each a mode of `xc3.exe` (the list is at the top of `runtime/main.c`): `--probe-kernel`,
`--probe-vkexec`, `--probe-nvn-tex` and `--probe-shader` cover most runtime changes. `--probe-vkexec` and
`--probe-shader` read `build\upd\shaders\jobs.json`, the list of shaders met in play. Play once, then write the list
with `.venv-py314\Scripts\python tools\shader_census.py --version upd --played`; before that both probes fail with
"jobs.json not found".

Shaders: `.venv-py314\Scripts\python tools\shader_census.py --version upd --translate` extracts every Maxwell shader
to `build\upd\shaders\` and runs it through the translator and `spirv-val`; failure groups go to `failures.txt`.
`tools\xlate_smoke.py` checks the translator alone, without game files.

## Reverse engineering (optional)

- Ghidra 12.1.2 with Adubbz's Ghidra-Switch-Loader in `toolchain\ghidra\` (JDK 21) opens the game modules (NSO).
- `tools\fetch_refs.sh` clones the upstream projects this port builds on into `refs\`, read-only.
