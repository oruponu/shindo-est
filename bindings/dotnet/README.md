# ShindoEst for .NET

This folder contains the .NET binding for shindo-est: the `ShindoEst` package (version 0.2.0, target framework `net10.0`) and its tests. The package calls functions in the `shindo_est_ffi` shared library through the [C ABI](../../README.md#c-abi) and bundles the library for six runtime identifiers: `linux-x64`, `linux-arm64`, `win-x64`, `win-arm64`, `osx-x64`, and `osx-arm64`. The Linux libraries are built on Ubuntu 24.04 and require glibc 2.34 or later and `libgcc_s.so.1`; musl-based distributions such as Alpine are not supported. The package is built in continuous integration (CI) but is not published to any package feed. It does not contain a model file.

The public API is in [src/ShindoEst](src/ShindoEst). It includes `Model` (`Open`, `FromBytes`, `Predict`, `StationTerm`, `ModelId`, `Manifest`, `Dispose`), `Library` (`Version`, `AbiVersion`, `SupportedAbiVersion`), `Intensity`, and the types `Hypocenter`, `Site`, `SiteResult`, and `SiteStatus`. See the [README](../../README.md#net) at the repository root for an example, the meaning of each input, and the changes from 0.1.0.

## Contents

| Path | Contents |
|---|---|
| `src/ShindoEst` | The library and its package definition. |
| `tests/ShindoEst.Tests` | Unit tests. They also check the predictions bit for bit against [tests/fixtures/bundle/expected.csv](../../tests/fixtures/bundle/expected.csv) and [tests/fixtures/station-term-bundle/expected.csv](../../tests/fixtures/station-term-bundle/expected.csv), treating two NaN values as equal. |
| `tests/ShindoEst.PackageCheck` | A console program that restores `ShindoEst` from the local feed in its `packages/` folder (see its `nuget.config`) and runs the same check, so the native library can come only from the package. |
| `tests/Shared` | Code shared by the two test projects. |
| `global.json` | Pins the SDK (10.0.400, with roll-forward to the latest patch) and the MSTest SDK. |
| `THIRD-PARTY-NOTICES.txt` | The licenses of the third-party code in the native libraries. It is included in the package. |

Run `dotnet` commands in this folder or below it. The CLI looks for `global.json` from the working directory upward, so a command run elsewhere in the repository may use a different SDK.

## Build and test

The tests load the native library from `target/release/` by default. From the repository root, build the library, then test from this folder:

```sh
cargo build -p shindo-est-ffi --release
cd bindings/dotnet
dotnet test ShindoEst.slnx
```

To use a library built elsewhere, set the `ShindoEstNativeDirectory` property to the folder that contains it, for example, `dotnet test ShindoEst.slnx -p:ShindoEstNativeDirectory=/path/to/folder/`. The test `RunsOnTheExpectedArchitecture` checks the process architecture against the `SHINDO_EST_EXPECTED_ARCH` environment variable (`x64` or `arm64`). When the variable is not set or is empty, the test fails under GitHub Actions (`GITHUB_ACTIONS` is `true`) and is inconclusive elsewhere.

## Pack

`dotnet pack` needs all six native libraries. Put them in a folder with the following layout and pass its path as `NativeAssetsDirectory`:

```text
native-assets/
  linux-x64/native/libshindo_est_ffi.so
  linux-arm64/native/libshindo_est_ffi.so
  win-x64/native/shindo_est_ffi.dll
  win-arm64/native/shindo_est_ffi.dll
  osx-x64/native/libshindo_est_ffi.dylib
  osx-arm64/native/libshindo_est_ffi.dylib
```

```sh
dotnet pack src/ShindoEst -c Release -p:NativeAssetsDirectory=/path/to/native-assets -o /path/to/nupkg
```

`dotnet pack` fails and lists the missing files if a library is absent. A relative path in `NativeAssetsDirectory` is resolved against the directory from which `dotnet` is run.

In CI, the `test` job of [.github/workflows/ci.yml](../../.github/workflows/ci.yml) uploads one `native-<rid>` artifact per platform, each with the library, `LICENSE`, and `THIRD-PARTY-NOTICES.txt`. The `pack` job arranges them in this layout, builds the package, checks its contents and the imports of the two Windows DLLs, and uploads it as the `ShindoEst-nupkg` artifact, which is kept for one day. The `package` job then runs PackageCheck on each platform for both fixtures (`tests/fixtures/bundle` and `tests/fixtures/station-term-bundle`).

## Run PackageCheck

From the repository root, create `bindings/dotnet/tests/ShindoEst.PackageCheck/packages/` if it does not exist, and copy the `.nupkg` into it (the folder is ignored by Git). NuGet does not extract a package again if the global packages folder already contains a package with the same ID and version, so start with an empty global packages folder and use it for both runs of PackageCheck:

```sh
cd bindings/dotnet
export NUGET_PACKAGES="$(mktemp -d)"
export SHINDO_EST_EXPECTED_ARCH=x64   # or arm64
dotnet run --project tests/ShindoEst.PackageCheck -c Release -- ../../tests/fixtures/bundle
dotnet run --project tests/ShindoEst.PackageCheck -c Release -- ../../tests/fixtures/station-term-bundle
```

Each run checks the fixture in the given folder. It prints the ABI version, the library version, the process architecture, and the runtime identifier. It ends with `package check: ok (<rows> rows)` when the predictions match the expected results in every row of `expected.csv`. The project fails before it runs if the restored package is not the one in `packages/`.

## Windows libraries

The `win-x64` and `win-arm64` libraries in the package are built for the `x86_64-pc-windows-gnullvm` and `aarch64-pc-windows-gnullvm` targets with the `+crt-static` target feature. They do not statically link any Microsoft runtime code and import only Windows system DLLs and the Universal CRT, which is part of Windows 10 and later. As a result, a Windows machine with .NET needs no separate installation of the VC++ runtime or `libunwind.dll`. Without `+crt-static`, the DLL depends on `libunwind.dll`. The MSVC build is still tested in CI, but it is never packaged.

The toolchain is llvm-mingw 20261202 (the `ucrt` build) from <https://github.com/mstorsjo/llvm-mingw/releases>: `llvm-mingw-20261202-ucrt-x86_64.zip` or `llvm-mingw-20261202-ucrt-aarch64.zip`. CI pins the SHA-256 of each zip in [.github/workflows/ci.yml](../../.github/workflows/ci.yml). To build a library locally, unpack the zip, add its `bin` directory to `PATH`, and run the following from the repository root, with the Rust version that CI uses (`RUST_VERSION` in `.github/workflows/ci.yml`, currently 1.99.1):

```sh
rustup toolchain install 1.99.1 --profile minimal
rustup target add x86_64-pc-windows-gnullvm --toolchain 1.99.1   # or aarch64-pc-windows-gnullvm
RUSTFLAGS="-C target-feature=+crt-static" cargo +1.99.1 build -p shindo-est-ffi --release --locked \
  --target x86_64-pc-windows-gnullvm
```

The library is `target/<target>/release/shindo_est_ffi.dll`. [.github/scripts/check-dll-imports.sh](../../.github/scripts/check-dll-imports.sh) checks that a DLL is built for the given architecture (x64 or arm64), that it imports only `KERNEL32.dll`, `ntdll.dll`, `api-ms-win-core-*` libraries, and `api-ms-win-crt-*` libraries, with at least one `api-ms-win-crt-*` library, and that the file is long enough to hold the raw data of all its sections. Run it from the repository root:

```sh
bash .github/scripts/check-dll-imports.sh target/x86_64-pc-windows-gnullvm/release/shindo_est_ffi.dll x64
```

The script needs `llvm-readobj`. It uses the one on `PATH` unless `LLVM_READOBJ` names another, such as the one in the `llvm-tools` component of the Rust toolchain (CI uses that one in the `pack` job).

## Update THIRD-PARTY-NOTICES.txt

The notice is written by hand, without a generator. Update it when the dependencies of `shindo-est-ffi`, the Rust version, or the llvm-mingw version change. The checks below cover the six targets of the package, except step 4, which covers only the two Windows targets (`x86_64-pc-windows-gnullvm` and `aarch64-pc-windows-gnullvm`).

1. List the crates that go into the shared libraries. For each of the six targets (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-gnullvm`, `aarch64-pc-windows-gnullvm`, `x86_64-apple-darwin`, `aarch64-apple-darwin`), run:

   ```sh
   cargo tree -p shindo-est-ffi -e normal --locked --target <target> --prefix none
   ```

   Take the union of the crate lists. `shindo-est` and `shindo-est-ffi` are covered by `LICENSE`.
2. For each crate, inspect the files distributed with that version (`~/.cargo/registry/src/*/<name>-<version>/`): the `license` field of its `Cargo.toml` and its license files. If a crate may be used under the MIT license alone (for example `MIT OR Apache-2.0`), use the MIT license. In the notice, give each crate's name, version, license, copyright notices, and the name of its license text. Write each license text once in section 4 and list the crates that use it. List the copyright notices for each crate.
3. Check the Rust standard library. Install the sources with `rustup component add rust-src --toolchain <version>`, and read `share/doc/rust/COPYRIGHT-library.html` and `share/doc/rust/licenses/*.txt` of the toolchain, and the `library/` sources, for the terms. For each of the six targets, find the crates that `std` depends on, with `cargo tree --manifest-path <rust-src>/library/Cargo.toml -p std --target <target>` if it works on the stable toolchain, and otherwise from `library/Cargo.lock` and the `[target.'cfg(...)'.dependencies]` of each crate. Follow step 2 for those crates as well.
4. Check the Windows code that the linker includes from the toolchain, using a linker map for each Windows library. This is also needed when the llvm-mingw version changes. From the repository root, build with the map options and the Rust version that CI uses (`cargo +1.99.1` below), for each Windows target:

   ```sh
   RUSTFLAGS="-C target-feature=+crt-static -C link-arg=-Wl,-Map=<name>.map -C link-arg=-Wl,-Xlink=-map:<name>-msvcstyle.map" \
     cargo +1.99.1 build -p shindo-est-ffi --release --locked --target <target>
   ```

   List the inputs that do not come from Rust. For llvm-mingw 20261202, they are object files from the MinGW-w64 runtime (`dllcrt2.o`, `libmingw32.a`, `libmingwex.a`, and the `libucrt_extra` objects in `libmsvcrt.a`) and LLVM libunwind. On x64 they also include the gdtoa objects and the printf objects (`mingw_fprintf.o`, `mingw_pformat.o`) of `libmingwex.a`, and ARM64 has neither. No object files from Microsoft or `libclang_rt` appeared in the linker maps. Then check the licenses of those objects:

   - Take the license text for the MinGW-w64 runtime from `COPYING.MinGW-w64-runtime.txt` in the llvm-mingw zip (under `x86_64-w64-mingw32/share/mingw32/`; the same file is under `aarch64-w64-mingw32/share/mingw32/`, and in the x64 zip the two are byte-identical), and the license text for LLVM libunwind from `libunwind/LICENSE.TXT` of llvm-project at the LLVM commit that `clang --version` of that llvm-mingw reports (6532c21545b74e8dbc62183785d397da73e2442e, the tag `llvmorg-23.1.7`, for 20261202).
   - Find the mingw-w64 commit that the toolchain was built from. In llvm-mingw, `build-mingw-w64.sh` at the release tag sets it in the line `: ${MINGW_W64_VERSION:=<commit>}` (for 20261202, 44440eafbd82db5accf0d0adb7ae07caf405a816). A tag release uses that default.
   - At that commit, read the header of the source file of each MinGW-w64 object in the map (for example `mingw-w64-crt/stdio/mingw_pformat.c` for `mingw_pformat.o`). `gh api repos/mingw-w64/mingw-w64/contents/<path>?ref=<commit>` is one way to fetch a source file. Check whether each file has a header that refers to `DISCLAIMER.PD` (public domain), a header that contains a copyright or permission notice, or no header. A notice that the MinGW-w64 runtime license text does not already contain, such as the permission notice of the printf code, must be copied into `THIRD-PARTY-NOTICES.txt`; the `[mingw-w64-printf]` text in section 4 is an example.
   - Update section 3 of the notice, and check that the imports of both DLLs still pass `check-dll-imports.sh`.

The notice may contain non-ASCII characters, because it reproduces license texts and copyright notices verbatim.
