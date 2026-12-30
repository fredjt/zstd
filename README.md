<p align="center"><img src="https://raw.githubusercontent.com/facebook/zstd/dev/doc/images/zstd_logo86.png" alt="Zstandard"></p>

> ## ⚡ GPU-accelerated fork of [zstd](https://github.com/facebook/zstd)
>
> This fork adds an **experimental CUDA match finder**: `zstd --gpu -1 <file>`
> moves the match-finding phase of compression onto an NVIDIA GPU, while
> literals, entropy coding and decompression stay on the CPU. Output is a
> standard zstd frame that any `zstd -d` decodes.
>
> The default build is unchanged and compiles zero GPU code — the GPU path is
> opt-in at build time (`make ZSTD_CUDA=1`). Details, build instructions and
> measured results:
> [GPU-accelerated match finding](#gpu-accelerated-match-finding-poc),
> `doc/gpu_poc_notes.md` and `doc/perf_results.md`.

__Zstandard__, or `zstd` as short version, is a fast lossless compression algorithm,
targeting real-time compression scenarios at zlib-level and better compression ratios.
It's backed by a very fast entropy stage, provided by [Huff0 and FSE library](https://github.com/Cyan4973/FiniteStateEntropy).

Zstandard's format is stable and documented in [RFC8878](https://datatracker.ietf.org/doc/html/rfc8878). Multiple independent implementations are already available.
This repository is a fork of the reference implementation, provided as an open-source dual [BSD](LICENSE) OR [GPLv2](COPYING) licensed **C** library,
and a command line utility producing and decoding `.zst`, `.gz`, `.xz` and `.lz4` files — extended here with the GPU-accelerated (CUDA) match finding described above.
Should your project require another programming language,
a list of known ports and bindings is provided on [Zstandard homepage](https://facebook.github.io/zstd/#other-languages).

**Fork CI status** (GitHub Actions on this repository):

[![CI status][ciBadge]][ciLink] [![Nightly status][nightlyBadge]][nightlyLink]

[ciBadge]: https://github.com/fredjt/zstd/actions/workflows/commit.yml/badge.svg "commit.yml: build and test suite on every push to dev"
[ciLink]: https://github.com/fredjt/zstd/actions/workflows/commit.yml
[nightlyBadge]: https://github.com/fredjt/zstd/actions/workflows/nightly.yml/badge.svg "Nightly: full test suite (daily cron, and on push to dev)"
[nightlyLink]: https://github.com/fredjt/zstd/actions/workflows/nightly.yml

## Benchmarks

For reference, several fast compression algorithms were tested and compared
on a desktop featuring a Core i7-9700K CPU @ 4.9GHz
and running Ubuntu 24.04 (`Linux 6.8.0-53-generic`),
using [lzbench], an open-source in-memory benchmark by @inikep
compiled with [gcc] 14.2.0,
on the [Silesia compression corpus].

[lzbench]: https://github.com/inikep/lzbench
[Silesia compression corpus]: https://sun.aei.polsl.pl//~sdeor/index.php?page=silesia
[gcc]: https://gcc.gnu.org/

| Compressor name         | Ratio | Compression| Decompress.|
| ---------------         | ------| -----------| ---------- |
| **zstd 1.5.7 -1**       | 2.896 |   510 MB/s |  1550 MB/s |
| brotli 1.1.0 -1         | 2.883 |   290 MB/s |   425 MB/s |
| [zlib] 1.3.1 -1         | 2.743 |   105 MB/s |   390 MB/s |
| **zstd 1.5.7 --fast=1** | 2.439 |   545 MB/s |  1850 MB/s |
| quicklz 1.5.0 -1        | 2.238 |   520 MB/s |   750 MB/s |
| **zstd 1.5.7 --fast=4** | 2.146 |   665 MB/s |  2050 MB/s |
| lzo1x 2.10 -1           | 2.106 |   650 MB/s |   780 MB/s |
| [lz4] 1.10.0            | 2.101 |   675 MB/s |  3850 MB/s |
| snappy 1.2.1            | 2.089 |   520 MB/s |  1500 MB/s |
| lzf 3.6 -1              | 2.077 |   410 MB/s |   820 MB/s |

[zlib]: https://www.zlib.net/
[lz4]: https://lz4.github.io/lz4/

The negative compression levels, specified with `--fast=#`,
offer faster compression and decompression speed
at the cost of compression ratio.

Zstd can also offer stronger compression ratios at the cost of compression speed.
Speed vs Compression trade-off is configurable by small increments.
Decompression speed is preserved and remains roughly the same at all settings,
a property shared by most LZ compression algorithms, such as [zlib] or lzma.

The following tests were run
on a server running Linux Debian (`Linux version 4.14.0-3-amd64`)
with a Core i7-6700K CPU @ 4.0GHz,
using [lzbench], an open-source in-memory benchmark by @inikep
compiled with [gcc] 7.3.0,
on the [Silesia compression corpus].

Compression Speed vs Ratio | Decompression Speed
---------------------------|--------------------
![Compression Speed vs Ratio](doc/images/CSpeed2.png "Compression Speed vs Ratio") | ![Decompression Speed](doc/images/DSpeed3.png "Decompression Speed")

A few other algorithms can produce higher compression ratios at slower speeds, falling outside of the graph.
For a larger picture including slow modes, [click on this link](doc/images/DCspeed5.png).


## The case for Small Data compression

Previous charts provide results applicable to typical file and stream scenarios (several MB). Small data comes with different perspectives.

The smaller the amount of data to compress, the more difficult it is to compress. This problem is common to all compression algorithms, and reason is, compression algorithms learn from past data how to compress future data. But at the beginning of a new data set, there is no "past" to build upon.

To solve this situation, Zstd offers a __training mode__, which can be used to tune the algorithm for a selected type of data.
Training Zstandard is achieved by providing it with a few samples (one file per sample). The result of this training is stored in a file called "dictionary", which must be loaded before compression and decompression.
Using this dictionary, the compression ratio achievable on small data improves dramatically.

The following example uses the `github-users` [sample set](https://github.com/facebook/zstd/releases/tag/v1.1.3), created from [github public API](https://developer.github.com/v3/users/#get-all-users).
It consists of roughly 10K records weighing about 1KB each.

Compression Ratio | Compression Speed | Decompression Speed
------------------|-------------------|--------------------
![Compression Ratio](doc/images/dict-cr.png "Compression Ratio") | ![Compression Speed](doc/images/dict-cs.png "Compression Speed") | ![Decompression Speed](doc/images/dict-ds.png "Decompression Speed")


These compression gains are achieved while simultaneously providing _faster_ compression and decompression speeds.

Training works if there is some correlation in a family of small data samples. The more data-specific a dictionary is, the more efficient it is (there is no _universal dictionary_).
Hence, deploying one dictionary per type of data will provide the greatest benefits.
Dictionary gains are mostly effective in the first few KB. Then, the compression algorithm will gradually use previously decoded content to better compress the rest of the file.

### Dictionary compression How To:

1. Create the dictionary

   `zstd --train FullPathToTrainingSet/* -o dictionaryName`

2. Compress with dictionary

   `zstd -D dictionaryName FILE`

3. Decompress with dictionary

   `zstd -D dictionaryName --decompress FILE.zst`


## Build instructions

`make` is the main build system of this project.
It is the reference, and other build systems are periodically updated to stay compatible.
However, small drifts and feature differences can be present, since perfect synchronization is difficult.
For this reason, when your build system allows it, prefer employing `make`.

### Makefile

Assuming your system supports standard `make` (or `gmake`),
just invoking `make` in root directory generates `zstd` cli at root,
and also generates `libzstd` into `lib/`.

Other standard targets include:
- `make install` : install zstd cli, library and man pages
- `make check` : run `zstd`, test its essential behavior on local platform

The `Makefile` follows the [GNU Standard Makefile conventions](https://www.gnu.org/prep/standards/html_node/Makefile-Conventions.html),
allowing staged install, standard compilation flags, directory variables and command variables.

For advanced use cases, specialized flags which control binary generation and installation paths are documented
in [`lib/README.md`](lib/README.md#modular-build) for the `libzstd` library
and in [`programs/README.md`](programs/README.md#compilation-variables) for the `zstd` CLI.

### cmake

A `cmake` project generator is available for generating Makefiles or other build scripts
to create the `zstd` binary as well as `libzstd` dynamic and static libraries.
The repository root now contains a minimal `CMakeLists.txt` that forwards to `build/cmake`,
so you can configure the project with a standard `cmake -S .` invocation,
while the historical `cmake -S build/cmake` entry point remains fully supported.

```bash
cmake -S . -B build-cmake
cmake --build build-cmake
```

By default, `CMAKE_BUILD_TYPE` is set to `Release`.

#### Support for Fat (Universal2) Output

`zstd` can be built and installed with support for both Apple Silicon (M1/M2) as well as Intel by using CMake's Universal2 support.
To perform a Fat/Universal2 build and install use the following commands:

```bash
cmake -S . -B build-cmake-debug -G Ninja -DCMAKE_OSX_ARCHITECTURES="x86_64;x86_64h;arm64"
cd build-cmake-debug
ninja
sudo ninja install
```

### Meson

A Meson project is provided within [`build/meson`](build/meson). Follow
build instructions in that directory.

You can also take a look at [`.github/workflows/dev-short-tests.yml`](.github/workflows/dev-short-tests.yml)
for an example about how Meson is used to build this project.

Note that default build type is **release**.

### VCPKG
You can build and install zstd [vcpkg](https://github.com/Microsoft/vcpkg/) dependency manager:

    git clone https://github.com/Microsoft/vcpkg.git
    cd vcpkg
    ./bootstrap-vcpkg.sh
    ./vcpkg integrate install
    ./vcpkg install zstd

The zstd port in vcpkg is kept up to date by Microsoft team members and community contributors.
If the version is out of date, please [create an issue or pull request](https://github.com/Microsoft/vcpkg) on the vcpkg repository.

### Conan

You can install pre-built binaries for zstd or build it from source using [Conan](https://conan.io/). Use the following command:

```bash
conan install --requires="zstd/[*]" --build=missing
```

The zstd Conan recipe is kept up to date by Conan maintainers and community contributors.
If the version is out of date, please [create an issue or pull request](https://github.com/conan-io/conan-center-index) on the ConanCenterIndex repository.

### Visual Studio (Windows)

Going into `build` directory, you will find additional possibilities:
- Projects for Visual Studio 2008 and 2010.
  + VS2010 project is compatible with VS2012, VS2013, VS2015 and VS2017.
- Automated build scripts for Visual compiler by [@KrzysFR](https://github.com/KrzysFR), in `build/VS_scripts`,
  which will build `zstd` cli and `libzstd` library without any need to open Visual Studio solution.
- It is now recommended to generate Visual Studio solutions from `cmake`

### Buck

You can build the zstd binary via buck by executing: `buck build programs:zstd` from the root of the repo.
The output binary will be in `buck-out/gen/programs/`.

### Bazel

You can integrate zstd into your Bazel project by using the module hosted on the [Bazel Central Repository](https://registry.bazel.build/modules/zstd).

## GPU-accelerated match finding (POC)

zstd ships an experimental, GPU-accelerated match finder (CUDA) used for the
`ZSTD_fast` strategy class (level 1). It replaces only the match-finding
phase; literals and entropy coding stay on the CPU.

**Prerequisites** : an NVIDIA GPU driver and a CUDA toolkit with `nvcc`
(12.x or newer, in `PATH` or as `CUDACXX`). Tested with driver 620.70,
CUDA 13.4 and a GeForce RTX 3070 (sm_86), and with CUDA 12.9 on a GTX
1050 Ti (sm_61) - pre-Volta GPUs need CUDA 12.x, CUDA 13 dropped sm_61.

**Building with GNU make** (from the repository root):

```sh
make ZSTD_CUDA=1 -j$(nproc)
```

**Building with CMake** (the GPU option defaults to off):

```sh
cmake -S . -B build -DZSTD_BUILD_GPU=ON
cmake --build build -j$(nproc)
```

The binary is `build/build/cmake/programs/zstd` (CMake) or `programs/zstd`
(make). Both run out of the build tree without `LD_LIBRARY_PATH`.

**Architecture targets** : the default build covers sm_80/86/89/90/120
(Ampere through Blackwell). To target other GPUs, override the list :

```sh
make ZSTD_CUDA=1 ZSTD_CUDA_ARCHS=61 -j$(nproc)
cmake -S . -B build -DZSTD_BUILD_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=61
```

(`ZSTD_CUDA_ARCHS=native` / `-DCMAKE_CUDA_ARCHITECTURES=native` builds for
the machine's own GPU only.)

**Usage** :

```sh
zstd --gpu -1 input            # GPU match finding (levels 1-5)
zstd --gpu -19 input           # GPU mode, but level 19 uses the lazy2/bt
                               # strategies : compresses on the CPU
                               # (see limitations)
```

`-T#` sets the number of CPU threads that encode the GPU's matches (default :
as without `--gpu`, up to 4). The frame is the same for any count above 1.

With more than one thread, the CPU compresses the start of each file (112 MB at
levels 1-2, 56 MB at 3-4, 32 MB at 5) while the GPU starts up, and files up to
1.5 times that size (2 times at levels 1-2) never use the GPU.
`ZSTD_GPU_CPU_START=<MB>` changes the amount; 0 turns this off, as does `-T1`.

`--long` works with `--gpu` and at least 2 threads : the CPU threads look for
matches far back while the GPU finds the near ones. On 1 GB of real files at `-3`
(RTX 3070, 4 threads), `--gpu --long` takes 1.4 s and gives 503 MB, `--long` on the
CPU 2.5 s and 512 MB. As without `--gpu`, it needs as much memory as the window
(128 MB, `--long=30` : 1 GB).

The library parameter is `ZSTD_c_gpuMatchFinder` (experimental) : 0 = off,
1 = on, N > 1 = on with N encoder threads.
Without a GPU (no driver, `CUDA_VISIBLE_DEVICES=` empty) or when the GPU
match finder fails to initialize, `--gpu` prints a one-time warning on
stderr and compresses on the CPU; the output is always a valid zstd frame.

**Persistent GPU server** (optional daemon, removes the per-process init
cost) : every `zstd --gpu` process pays for starting CUDA and shutting it
down (~0.2 s, part of it hidden). A small standalone daemon can host the
match finder instead, and clients never initialize CUDA. This is the fastest
way to use `--gpu` for many files : on real files (RTX 3070, 4 threads), 256 MB
at `-3` take 0.15 s, against 0.33 s without it and 0.57 s on the CPU. The frames
are those of a local run with `ZSTD_GPU_CPU_START=0`; without that, a local run
compresses its first 24-112 MB on the CPU while CUDA starts.

```sh
# on the GPU machine : build (needs nvcc) and start the daemon
sh gpu_server/build.sh
./gpu_server/zstd_gpu_server &       # listens on /tmp/zstd_gpu_server.sock

# on a client : set ZSTD_GPU_SERVER and compress as usual
ZSTD_GPU_SERVER=1 zstd --gpu -1 input
```

With `ZSTD_GPU_SERVER=auto`, `zstd --gpu` starts the daemon itself when it is
not running yet (that run compresses on the CPU until it is ready) :

```sh
export ZSTD_GPU_SERVER=auto
zstd --gpu -3 input
```

Such a daemon belongs to the user (its socket is in `$XDG_RUNTIME_DIR`, or
`/tmp`), and exits after `ZSRV_IDLE_SEC` seconds without work (default 300);
until then it holds ~200 MB of GPU memory. There is one per value of
`CUDA_VISIBLE_DEVICES`. The program is searched next to `zstd`, in
`../gpu_server` from there, and in the `PATH`, or it is `ZSTD_GPU_SERVER_BIN`.
Without it, or if it does not work, the GPU is used as usual.

The daemon and its three tools can also be built through CMake instead
(opt-in `ZSTD_BUILD_GPU_SERVER`, needs nvcc ; `build.sh` above stays the
zero-CMake path) :

```sh
cmake -S . -B build -DZSTD_BUILD_GPU_SERVER=ON
cmake --build build -j
# binaries land in build/build/cmake/gpu_server/ :
#   zstd_gpu_server  gpu_server_probe  gpu_mf_local  gpu_mf_probe
```

The socket path defaults to `/tmp/zstd_gpu_server.sock` ; daemon and
clients both read `ZSTD_GPU_SERVER_SOCK` to point elsewhere.
`ZSTD_GPU_SERVER` takes `auto`, or any other non-empty value than `0`.
Only one daemon runs per socket. The daemon
serves up to 64 concurrent clients (one thread per connection), keeps the
warmed match finder alive between runs (`ZSRV_KEEPALIVE=0` disables), and
frees its VRAM after `ZSRV_IDLE_SEC` seconds without a client (default
300). Input and sequences move through shared memory (which clients of the
same daemon use in turn) rather than the socket. If the daemon is unreachable or busy, the client prints a one-time
warning and compresses on the CPU, as without a GPU. Protocol, tuning
knobs and measurements : `doc/gpu_poc_notes.md` (section G43).

**POC limitations** (see `doc/gpu_poc_notes.md` and `doc/perf_results.md`) :
match finding only (no GPU entropy coding, decompression, streaming API,
dictionaries); levels 1-5 only - the device kernels implement the
`fast`, `dfast` and `greedy` strategies, while level 6+ (`lazy`/`bt`) stays
on the CPU; one GPU context per process. Speed depends on the data and the
machine. On real files (RTX 3070, 4 threads), `--gpu -3` takes about a third less
time than the CPU at 256 MB and less than half as long at 1 GB, for output of the
same size (-0.9% to +0.1%). `-1` gives 1-4% smaller output than the CPU, and is
faster on larger files (about 40% at 1 GB). See G51 to G66 in
`doc/perf_results.md`.

## Testing

You can run quick local smoke tests by running `make check`.
If you can't use `make`, execute the `playTest.sh` script from the `src/tests` directory.
Two env variables `$ZSTD_BIN` and `$DATAGEN_BIN` are needed for the test script to locate the `zstd` and `datagen` binary.
For information on CI testing, please refer to `TESTING.md`.

## Status

Zstandard is deployed within Meta and many other large cloud infrastructures,
to compress humongous amounts of data in various formats and use cases.
It is also continuously fuzzed for security issues by Google's [oss-fuzz](https://github.com/google/oss-fuzz/tree/master/projects/zstd) program.

## License

Zstandard is dual-licensed under [BSD](LICENSE) OR [GPLv2](COPYING).

## Contributing

The `dev` branch is the one where all contributions are merged before reaching `release`.
Direct commit to `release` are not permitted.
For more information, please read [CONTRIBUTING](CONTRIBUTING.md).
