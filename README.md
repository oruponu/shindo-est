# shindo-est

shindo-est predicts the JMA instrumental seismic intensity at given sites from a hypocenter (latitude, longitude, depth, JMA magnitude Mj) and site parameters (latitude, longitude, ARV, and station term). The ARV is the amplification factor of peak ground velocity relative to engineering bedrock. Each model takes either the ARV or the station term as input. A station term estimates the typical difference between the instrumental intensity at a station and the intensity expected there from observations at nearby stations. A positive value means that the station typically records a higher intensity than expected. Instead of a ground-motion attenuation equation, shindo-est uses LightGBM models trained on past intensity observations. It is written in Rust.

> **Status:** This is an experimental project under active development. The API, the model format, and the estimated intensities may change at any time.

> **Notice:** shindo-est is intended for research and visualization only. Its outputs are estimates, not official earthquake information or earthquake predictions. It is not intended for ground-motion forecasting services or other safety-critical applications. Users must comply with applicable laws and regulations, including Japan's Meteorological Service Act. Under Article 17 of the Act, providing forecasting services for earthquake ground motion requires a license from the Director-General of the Japan Meteorological Agency (JMA).

## Model files

A model file is a binary file that contains everything needed to make predictions: the two LightGBM forests (a felt classifier and an intensity regressor), the Slab2 grids of the Pacific slab, and a manifest with information such as the model ID and the training period. A model file in layout 2 also contains a table of station terms by station number. The format is described in [docs/model-format.md](docs/model-format.md).

Besides latitude and longitude, a model takes one more value for each site as input. In a layout 1 file (`feature_version` 1 in the manifest), both the classifier and the regressor take the ARV, and in a layout 2 file (`feature_version` 2), both take the station term. Every prediction interface requires both the ARV and the station term to be valid, regardless of which one the model takes as input. The ARV must be finite and positive, and the station term must be finite. A station term of 0 represents no systematic difference between the intensity at the site and the intensity expected there from observations at nearby stations. Use 0 for each site whose station term is unknown. The core library, the C ABI, and the Python, .NET, and WebAssembly bindings can look up a station term by station number in the model file's table. The caller then passes the returned value as the station term when requesting a prediction at that station. If the model file is in layout 1 or the number is not in the table, the lookup gives a station term of 0. Each station number in the table consists of 1 to 32 ASCII alphanumeric characters. The lookup matches the station number exactly, without trimming or normalization.

To pack a model file in layout 1 from a manifest, two models in LightGBM's text format, and the Kuril and Izu-Bonin grids as `lon,lat,depth,thickness` CSV files, run:

```sh
cargo run --release -p shindo-est-cli -- pack manifest.txt classifier.txt regressor.txt kuril.csv izu_bonin.csv model.bin
```

If the manifest has `feature_version` 2, `pack` also requires the table of station terms as a CSV file ([format](docs/cli.md#table-of-station-terms)), given with `--station-terms` directly after `pack`:

```sh
cargo run --release -p shindo-est-cli -- pack --station-terms station_terms.csv manifest.txt classifier.txt regressor.txt kuril.csv izu_bonin.csv model.bin
```

The model `jma-2004-2024-no-arv-1` is available in the release [model/jma-2004-2024-no-arv-1](https://github.com/oruponu/shindo-est/releases/tag/model/jma-2004-2024-no-arv-1). Its model file is in layout 1, but neither the classifier nor the regressor splits on `log_arv`, so any finite, positive ARV gives the same predictions. The model `jma-2004-2024-cabinet-office-1`, which uses the ARV in its predictions, has been built but has not been published. The model `jma-2004-2024-station-term-1`, which uses station terms, is available in the release [model/jma-2004-2024-station-term-1](https://github.com/oruponu/shindo-est/releases/tag/model/jma-2004-2024-station-term-1). Its model file is in layout 2. Use this model for predictions at seismic intensity stations in its table, and `jma-2004-2024-no-arv-1` for arbitrary sites and for stations that are not in the table. The evaluation used separate models trained on data from 2004 to 2019. None of the stations left out of training had a station term in this evaluation. At those stations, the model with station terms underestimated observed intensities of 2.5 or more by a larger margin on average than the model without station terms did. The demo page at https://shindo-est.oruponu.net can show the predictions of both published models. [docs/model-card.md](docs/model-card.md) describes these two models, including their evaluation results and limitations, and outlines the unpublished model that uses the ARV. [tests/fixtures/bundle](tests/fixtures/bundle) contains a small synthetic model file in layout 1, and [tests/fixtures/station-term-bundle](tests/fixtures/station-term-bundle) contains one in layout 2.

## Supported platforms

Continuous integration ([.github/workflows/ci.yml](.github/workflows/ci.yml)) checks shindo-est on the following platforms using Rust 1.99.1 and Python 3.15:

- Linux x64 and ARM64
- Windows x64 and ARM64, with the MSVC toolchain and with the `gnullvm` target for the shared library in the .NET package (see the .NET section)
- macOS x64 and ARM64

On each platform, CI runs the Rust tests and builds and runs a C program that calls the shared library. CI also compares the predictions of the core, the C ABI, the command-line interface, the Python binding, and the .NET binding bit for bit with the reference values in [tests/fixtures/bundle/expected.csv](tests/fixtures/bundle/expected.csv) and [tests/fixtures/station-term-bundle/expected.csv](tests/fixtures/station-term-bundle/expected.csv). In addition, CI verifies that Rust, Python, and .NET run natively, not under emulation. The WebAssembly module is the same on every platform, so it is built and tested once, on Linux x64.

CI builds and tests the Windows `gnullvm` libraries and packs the .NET binding and the native libraries for all six platforms into a single `.nupkg`. On each platform, it then restores that `.nupkg` and checks that the packaged library, without requiring Rust, reproduces the predictions in every row of both `expected.csv` files. The Windows libraries in the package are built for the `x86_64-pc-windows-gnullvm` and `aarch64-pc-windows-gnullvm` targets with llvm-mingw, so they do not require the Visual C++ Redistributable; the MSVC build is tested but not packaged.

## Command line

The `shindo-est-cli` crate provides the `shindo-est` command for packing and inspecting model files and for processing prediction requests:

```sh
cargo build --release -p shindo-est-cli
```

`shindo-est predict` loads a model file once and then reads requests from standard input until it reaches EOF. Each request is a single-line JSON object. The command writes a single-line JSON response for each request, in the order received, and flushes standard output after each response. This lets another program keep the process running and send requests as needed:

```sh
echo '{"id": 1, "hypocenter": {"latitude": 35.02, "longitude": 140.02, "depth": 80.0, "magnitude": 6.5}, "sites": [{"latitude": 35.02, "longitude": 140.02, "arv": 1.0}]}' \
  | target/release/shindo-est predict --model tests/fixtures/bundle/model.bin
```

```json
{"id":1,"model_id":"synthetic-fixture","offset":0.0,"results":[{"status":"ok","class":"4","instrumental":3.9000000000000004,"probability":0.9088770389851438,"regression":3.9000000000000004}]}
```

A site may also have a `station_term`, which is 0 if omitted. `predict` does not take station numbers or look up station terms in the model file, so the caller must supply any nonzero station terms.

See [docs/cli.md](docs/cli.md) for details on the commands, request and response formats, and error codes.

## C ABI

The `shindo-est-ffi` crate builds a shared library that exposes a C API:

```sh
cargo build --release -p shindo-est-ffi
```

The library is named `shindo_est_ffi.dll` on Windows, `libshindo_est_ffi.so` on Linux, and `libshindo_est_ffi.dylib` on macOS, and is placed in `target/release/`. On Windows, the import library is `shindo_est_ffi.dll.lib` with the MSVC toolchain and `libshindo_est_ffi.dll.a` with the GNU toolchain. The header [crates/shindo-est-ffi/include/shindo_est.h](crates/shindo-est-ffi/include/shindo_est.h) documents each function and its error codes, and the order in which `shindo_est_predict` checks its arguments.

```c
#include <stdint.h>
#include <stdio.h>

#include "shindo_est.h"

int main(void) {
  if (shindo_est_abi_version() != SHINDO_EST_ABI_VERSION) {
    fprintf(stderr, "unsupported ABI version\n");
    return 1;
  }

  shindo_est_model *model = NULL;
  int32_t code =
      shindo_est_model_open_file("tests/fixtures/bundle/model.bin", &model);
  if (code != SHINDO_EST_OK) {
    fprintf(stderr, "%s\n", shindo_est_error_message(code));
    return 1;
  }

  // The fixture is in layout 1, so the lookup writes 0 to station_term.
  // The second site has no station number and no known station term, so 0
  // is passed.
  double station_term = 0.0;
  code = shindo_est_model_station_term(model, "0990003", &station_term);
  if (code != SHINDO_EST_OK) {
    fprintf(stderr, "%s\n", shindo_est_error_message(code));
    shindo_est_model_close(model);
    return 1;
  }

  shindo_est_hypocenter hypocenter = {35.02, 140.02, 80.0, 6.5};
  shindo_est_site sites[2] = {{35.02, 140.02, 1.0, station_term},
                              {40.0, 135.0, 1.0, 0.0}};
  shindo_est_options options = {.size = sizeof options, .offset = 0.2};
  shindo_est_result results[2];
  code = shindo_est_predict(model, &hypocenter, sites, 2, &options, results);
  if (code == SHINDO_EST_OK) {
    for (int index = 0; index < 2; ++index) {
      const char *label =
          shindo_est_intensity_label(results[index].intensity_class);
      printf("%.2f %s\n", results[index].instrumental,
             label != NULL ? label : "-");
    }
  } else {
    fprintf(stderr, "%s\n", shindo_est_error_message(code));
  }

  shindo_est_model_close(model);
  return code == SHINDO_EST_OK ? 0 : 1;
}
```

- The ABI version is 2. Before calling any other function, check that the value returned by `shindo_est_abi_version()` equals `SHINDO_EST_ABI_VERSION` defined in the header. If the two differ, do not use the library. Version 0.2.0 added the station term to `shindo_est_site`, changing the layout of the structure. Programs built against the header of version 0.1.0 (ABI version 1) must be rebuilt against the header of version 0.2.0 (ABI version 2). Code that sets the fields of a site one by one must also set `station_term` (0 if it is unknown).
- A `shindo_est_site` has four values: latitude, longitude, ARV, and station term. `shindo_est_model_station_term` looks up the station term for a station number given as a NUL-terminated UTF-8 string. It writes 0 if the model file has no table or if the number is not in the table. The header describes its errors.
- Functions that report errors return an `int32_t` status code, with `SHINDO_EST_OK` (0) indicating success. `shindo_est_error_message` returns a description of a code. If `shindo_est_predict` returns an error, it leaves the results unchanged.
- The caller allocates the results, one `shindo_est_result` per site. A result's `status` indicates whether an intensity was predicted for the site. If not, its floating-point fields are NaN and its `intensity_class` is -1.
- Multiple threads may call `shindo_est_predict` and `shindo_est_model_station_term` concurrently with the same model handle. Close the handle only once, after all calls have completed. The strings returned by `shindo_est_model_id` and `shindo_est_model_manifest` become invalid when the handle is closed.
- Initialize `shindo_est_options` with `{ .size = sizeof options }` and set the other fields as needed, except `reserved`, which must stay zero. Any field other than `size` that is left at zero takes its default. Passing NULL for the options uses the defaults for all options. The `size` field allows callers and libraries built against different header versions to exchange the options structure as long as the ABI version is the same. If a caller sets a field that the library does not know, the library returns `SHINDO_EST_ERROR_UNSUPPORTED_OPTION` instead of silently ignoring the setting.

## Python

The `shindo-est-py` crate builds the `shindo_est` Python module with PyO3 and maturin. It requires Rust, Python 3.15 or later, and NumPy 2.5 or later. To build and install it from the repository root, run:

```sh
pip install ./crates/shindo-est-py
```

```python
import shindo_est

model = shindo_est.Model.open("tests/fixtures/bundle/model.bin")
hypocenter = shindo_est.Hypocenter(35.02, 140.02, 80.0, 6.5)
# The fixture is in layout 1, so the lookup returns 0.
# The second site has no station number and no known station term, so 0 is
# passed.
station_terms = [model.station_term("0990003"), 0.0]
prediction = model.predict(
    hypocenter,
    [35.02, 40.0],
    [140.02, 135.0],
    [1.0, 1.0],
    site_station_term=station_terms,
    offset=0.2,
)
for instrumental, intensity_class in zip(
    prediction.instrumental, prediction.intensity_class
):
    label = shindo_est.intensity_label(intensity_class)
    print(f"{instrumental:.2f} {label or '-'}")
```

```text
4.10 4
4.00 4
```

- `predict` takes the sites' latitudes, longitudes, and ARVs as three one-dimensional arrays or lists of equal length, and their station terms as the keyword argument `site_station_term`, an array or list of the same length. If `site_station_term` is omitted or `None`, every site has a station term of 0. `predict` returns a `Prediction` whose arrays `status`, `intensity_class`, `instrumental`, `probability`, and `regression` have one element per site. `site_station_term`, `offset`, and `max_threads` are keyword-only. A site whose ARV is not finite and positive, or whose station term is not finite, gets `STATUS_INVALID_INPUT`, whichever value the model takes as input (see [Model files](#model-files)).
- `station_term` looks up the station term by station number. The number must be a `str`, such as `"0990003"`. An `int` is not accepted because it cannot keep leading zeros. `station_term` returns the station term from the table, or 0.0 if the model file has no table or the number is not in the table.
- A site's `status` is `STATUS_OK`, `STATUS_OUT_OF_SCOPE`, or `STATUS_INVALID_INPUT`. For a site whose status is not `STATUS_OK`, the floating-point results are NaN and `intensity_class` is -1. An invalid hypocenter or offset raises `InputError`, and a file that is not a valid model raises `ModelFileError`.
- `predict` releases the GIL while it computes, so Python threads can share one model. A model cannot be pickled, so open the file in each process instead of passing a model to `multiprocessing`.

`SlabGeometry` computes the model input features used to build training data. Each row pairs a hypocenter with a site, and the columns follow `FEATURE_NAMES`. The features are those of `feature_version` 1, and the constant `FEATURE_VERSION` is 1. Column 10 (counting from 0) is `log_arv`; in `feature_version` 2, it holds the station term instead. [training/README.md](training/README.md#training-a-model-with-the-station-term) describes how to give training rows station terms without data leakage. The following example computes the features of `feature_version` 1:

```python
slabs = shindo_est.SlabGeometry.read("data/slab2/kur.csv", "data/slab2/izu.csv")
features = slabs.features(
    hypocenter_latitude=[38.0, 38.0],
    hypocenter_longitude=[142.5, 142.5],
    hypocenter_depth=[40.0, 40.0],
    hypocenter_magnitude=[7.0, 7.0],
    site_latitude=[36.0, 39.7],
    site_longitude=[140.0, 141.1],
    site_arv=[1.0, 1.5],
)
slab_top = features[:, shindo_est.FEATURE_NAMES.index("slab_top")]
print(features.shape, slab_top.round(1))
```

```text
(2, 14) [66.6 78.9]
```

`features` does not validate its inputs. NaN inputs propagate to the features that depend on them, except that `path_frac` is 0 when any latitude, longitude, or depth is NaN. Convert the features to float32 before passing them to LightGBM: the models are trained on float32 features, and shindo-est rounds every feature to float32 before evaluating the trees.

## .NET

The `ShindoEst` package in [bindings/dotnet](bindings/dotnet) calls the shared library from .NET 10 or later. The package is built in CI and uploaded as the `ShindoEst-nupkg` artifact, but is not published to any package feed. Artifacts are kept for one day, so to get one, run the `CI` workflow manually using `workflow_dispatch` (for example, in your own fork) and download `ShindoEst-nupkg` from the run.

Put the `.nupkg` in a folder and add the folder as a package source in a `nuget.config` next to your project, as [bindings/dotnet/tests/ShindoEst.PackageCheck](bindings/dotnet/tests/ShindoEst.PackageCheck) does. Then reference `ShindoEst` version 0.2.0. All builds use the same package version, and NuGet keeps the copy it has already extracted in its global packages folder, so when you replace the `.nupkg`, delete the `shindoest` folder from the global packages folder or set `NUGET_PACKAGES` to an empty folder.

The package contains the native library for each supported platform but no model file. The Linux libraries are built on Ubuntu 24.04 and require glibc 2.34 or later and `libgcc_s.so.1`; musl-based distributions such as Alpine are not supported. [bindings/dotnet/README.md](bindings/dotnet/README.md) describes how to build, test, and pack the .NET binding.

```csharp
using System;
using ShindoEst;

using var model = Model.Open("tests/fixtures/bundle/model.bin");
var hypocenter = new Hypocenter(35.02, 140.02, 80.0, 6.5);
// The fixture is in layout 1, so the lookup returns 0.
// The second site has no station number and no known station term, so 0 is
// passed.
Site[] sites =
[
    new(35.02, 140.02, 1.0, model.StationTerm("0990003")),
    new(40.0, 135.0, 1.0, 0.0),
];
foreach (var result in model.Predict(hypocenter, sites, offset: 0.2))
{
    Console.WriteLine($"{result.Instrumental:F2} {Intensity.Label(result.IntensityClass) ?? "-"}");
}
```

```text
4.10 4
4.00 4
```

- The `Site` constructor takes a latitude, a longitude, an ARV, and an optional station term (0 by default), in that order. `Predict` takes the sites as a `ReadOnlySpan<Site>`. A site whose ARV is not finite and positive, or whose station term is not finite, gets `SiteStatus.InvalidInput`, whichever value the model takes as input (see [Model files](#model-files)). A `Hypocenter` is a latitude, a longitude, a depth, and a JMA magnitude Mj, in that order.
- `Model.StationTerm` looks up the station term by station number. It returns 0 if the model file has no table or if the number is not in the table.
- Version 0.2.0 added `StationTerm` as the fourth parameter of the `Site` constructor. This change breaks compatibility with 0.1.0. Code compiled against 0.1.0 must be recompiled. Code that deconstructs a `Site` into three components must be changed to account for all four components; use `_` to discard the station term if it is not needed.
- `Predict` returns one `SiteResult` per site. A site's `Status` is `SiteStatus.Ok`, `OutOfScope`, or `InvalidInput`. For a site whose status is not `Ok`, the floating-point results are NaN and `IntensityClass` is -1. `offset` and `maxThreads` are optional.
- An invalid hypocenter or offset throws `InputException`, and invalid model data, whether loaded from a file or from bytes, throws `ModelFileException`. A negative `maxThreads` throws `ArgumentOutOfRangeException`. A model file that cannot be read throws `System.IO.IOException`, and a native library with an unsupported ABI version throws `IncompatibleLibraryException`. A path that contains a NUL character throws `ArgumentException`. Calling `Predict` or `StationTerm` on a disposed model throws `ObjectDisposedException`. Passing a null station number to `StationTerm` throws `ArgumentNullException`. `InputException` and `ModelFileException` derive from `ShindoEstException`. `ShindoEstException` itself is thrown for error codes that have no dedicated exception type. These are codes 1 to 6, code 99 for a panic in the native library, and any code the binding does not recognize. Calls made by the binding should never produce codes 1 to 6. `IncompatibleLibraryException` does not derive from `ShindoEstException`.
- Any number of threads may call `Predict` and `StationTerm` on the same `Model` concurrently. `Dispose` may be called while these calls are in progress. The native model stays open until all native calls using it have finished. A call to `Predict` or `StationTerm` that races with `Dispose` may throw `ObjectDisposedException`. `Dispose` may be called more than once. Dispose a model when you are done with it, for example with `using`.

## Web page

[web/](web) contains a page that runs shindo-est models in the browser using WebAssembly. It compares the predicted intensity classes of one or more models with observations from past quakes and estimates from an attenuation relation on side-by-side maps. It can also predict intensities for a hypocenter that the user enters, and it is available in Japanese and English. The demo is hosted at https://shindo-est.oruponu.net with the models `jma-2004-2024-station-term-1` and `jma-2004-2024-no-arv-1`, the JMA station list, and data for 20 past quakes. When the page opens, it loads the station list and the quake files. It loads each model when a map first shows its predictions. GitHub Actions deploys the page from `main` ([.github/workflows/deploy.yml](.github/workflows/deploy.yml)). The page can also be built and run locally with other files. The base map is drawn from files in [web/public/map/](web/public/map) derived from the JMA GIS data of forecast areas. These files are licensed under the Public Data License (Version 1.0). [web/README.md](web/README.md) describes how to build and open the page and which files it reads.

## Training

The `training` package builds training data from the JMA seismic intensity bulletin and ARV values derived from the Cabinet Office's seismic intensity increments. It computes the features using the `shindo_est` module. It compares variants of the LightGBM training settings, evaluates the selected settings once on earthquakes from 2020 to 2024, and trains the models described in [docs/model-card.md](docs/model-card.md). The two published models are trained in the same way, with an ARV of 1.0 assigned to every station and without the Cabinet Office's data. One of them also uses station terms, which are computed from the bulletin. Users must obtain the source data files themselves; they are not included in the repository. [training/README.md](training/README.md) describes the requirements, the data sources and their terms of use, and the commands.

## License

The code is licensed under the MIT License. Data sources and their terms are listed in [NOTICE](NOTICE).
