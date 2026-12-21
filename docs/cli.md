# Command line

The `shindo-est` command packs and inspects model files. It also loads a
model file and processes prediction requests over standard input and standard
output. This document describes the commands and the request and response
formats for programs written in any language that invoke the command.

Build it from the repository root with:

```sh
cargo build --release -p shindo-est-cli
```

The command is placed at `target/release/shindo-est` (`shindo-est.exe` on
Windows).

## Commands

```text
shindo-est info <model>
shindo-est pack [--station-terms <station_terms>]
                <manifest> <classifier> <regressor> <kuril> <izu_bonin> <out>
shindo-est predict --model <model> [--max-threads <n>]
shindo-est --help | --version
```

- `info` prints the manifest of a model file. For a model file with a table of
  station terms, the line `station_term_count=<n>` follows, where `<n>` is the
  number of rows in the table. This line is not part of the manifest.
- `pack` packs a manifest, the classifier and the regressor in LightGBM's text
  format, and the Kuril and Izu-Bonin grids as `lon,lat,depth,thickness` CSV
  files into a model file (see [model-format.md](model-format.md)).

  Before writing the packed bytes, it checks that they can be read as a model
  file. It replaces `<out>` only after the new file has been written, read
  back, and verified to match the packed bytes.

  `--station-terms` gives the table of station terms as a CSV file (see
  [Table of station terms](#table-of-station-terms)). If the manifest has
  `feature_version` 2, the option is required; otherwise, it is an error. It
  must come directly after `pack`, at most once.
- `predict` loads the model file once and processes requests, one per line,
  until standard input reaches EOF. `--max-threads` sets the maximum number of
  threads used to process each request. It accepts an integer of at least 1.
  The default is the number of logical CPUs. The thread limit does not affect
  the responses.

### Table of station terms

The first line of the CSV file is the header `number,station_term`. Each line
after it gives one station, in any order:

```text
number,station_term
0990003,0.125
9990001,0.4
```

- A station number is 1 to 32 ASCII letters and digits. It is case-sensitive
  and keeps its leading zeros. No number may appear twice.
- A station term is a finite number.
- The table has 1 to 65,536 stations. Empty lines after the header are skipped.
- The file is UTF-8 without a byte order mark. Lines end with LF or CRLF.
- Spaces and quotation marks are not removed, so a line that has them is an
  error.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. For `predict`, standard input reached EOF or standard output was closed. |
| 1 | The command failed. Standard error contains the error and its causes, starting with `shindo-est: `. |
| 2 | The command-line arguments are invalid. Standard error contains the error and usage information. |

## Requests and responses for `predict`

Each nonblank line of standard input is treated as a request, which must be
a JSON object encoded in UTF-8. Each request gets exactly one response, a JSON
object on one line of standard output, in the order of the requests.
Standard output is flushed after each response, so a program can keep the
command running and send a request whenever it needs to.

- A line ends with LF or with CRLF, and the last line may have no line break.
- A line containing only JSON whitespace (spaces, tabs, and CR) is skipped.
  No response is produced.
- A line longer than 16 MiB (16,777,216 bytes, excluding the line break)
  produces a `request_too_large` error response. The next line is processed as
  usual. A request for 4,400 sites is typically 0.2 to 0.3 MB, and about
  0.1 MB more with station terms.
- An invalid line gets an error response, and the next line is processed as
  usual.

### Requests

```json
{"id": 7, "hypocenter": {"latitude": 35.02, "longitude": 140.02, "depth": 80.0, "magnitude": 6.5}, "sites": [{"latitude": 35.02, "longitude": 140.02, "arv": 1.0}, {"latitude": 35.05, "longitude": 140.05, "arv": 0.0}], "options": {"offset": 0.2}}
```

| Key | Value |
|---|---|
| `id` | Optional. Any JSON value, which the response repeats as written. |
| `hypocenter.latitude`, `hypocenter.longitude` | Degrees. |
| `hypocenter.depth` | km. `null` if unknown. |
| `hypocenter.magnitude` | JMA magnitude (Mj). `null` if unknown. |
| `sites` | An array of sites, which may be empty. |
| `sites[].latitude`, `sites[].longitude` | Degrees. |
| `sites[].arv` | Amplification of peak ground velocity relative to engineering bedrock. |
| `sites[].station_term` | Optional, 0 by default. How much higher or lower the instrumental intensity at the site typically is than at the stations around it. Positive values indicate higher intensity at the site. |
| `options` | Optional. |
| `options.offset` | Optional, 0 by default. An amount added to the instrumental intensity. |

All listed keys in `hypocenter` are required, as are those in each site other
than `station_term`. Unknown keys are not allowed in the request,
`hypocenter`, `options`, or site objects; the value of `id` may be any JSON.
The request, `hypocenter`, and each entry in `sites` must be JSON objects, not
arrays of values, as must `options` when present.

`predict` does not take station numbers and does not look up station terms in
the model file, so the caller supplies the station term of each site. If it is
unknown, omit `station_term` or set it to 0. Do not set it to `null`, which
makes the site invalid.

No model uses both the ARV and the station term of a site (see
[model-format.md](model-format.md)), but both must be valid for every model:
the ARV must be positive even for a model that uses station terms, and the
station term must be a finite number even for a model that does not.

### Numbers

- In numeric fields, `null` represents NaN (an unknown value). Whether NaN is
  valid depends on the field, as described in the following sections.
- Numbers in requests, except those in `id`, are rounded to the nearest
  IEEE 754 binary64 value. A number too large to represent as a finite
  binary64 value, such as `1e400`, results in an `invalid_json` error.
- Finite binary64 values in responses are written as decimals that round-trip
  to the same values. Nonfinite values in responses are written as `null`.
- The `id` value is not converted to binary64. It is repeated as written, so
  values such as `18446744073709551617` and `1.0e+2` are preserved.

### Responses

The response to the request above:

```json
{"id":7,"model_id":"synthetic-fixture","offset":0.2,"results":[{"status":"ok","class":"4","instrumental":4.1000000000000005,"probability":0.9308615796566531,"regression":3.9000000000000004},{"status":"invalid_input","reason":"invalid_arv","class":null,"instrumental":null,"probability":null,"regression":null}]}
```

A response is written as a single-line JSON object without added formatting
whitespace. It includes `id` only if the request has one, followed by
`model_id` (from the model's manifest), `offset`, and `results`. The `results`
array contains one entry per site, in the same order as `sites`. Each entry
has these keys, in this order:

| Key | Value |
|---|---|
| `status` | `ok`, `out_of_scope`, or `invalid_input`. |
| `reason` | Only when `status` is not `ok`: why the site got no intensity (see below). |
| `class` | The JMA seismic intensity class of `instrumental`: `"0"` to `"4"`, `"5-"`, `"5+"`, `"6-"`, `"6+"`, or `"7"`. `null` without an intensity. |
| `instrumental` | The instrumental intensity, with the offset. |
| `probability` | The probability that the JMA seismic intensity at the site is 1 or higher, with the offset applied. |
| `regression` | The regressor's instrumental intensity before the offset, for diagnosis. |

If `status` is not `ok`, `class`, `instrumental`, `probability`, and
`regression` are all `null`.

| `status` | `reason` | When |
|---|---|---|
| `invalid_input` | `invalid_latitude` | The site's latitude is `null` or not within -90 to 90. |
| `invalid_input` | `invalid_longitude` | The site's longitude is `null` or not within -180 to 180. |
| `invalid_input` | `invalid_arv` | The site's ARV is `null` or not positive. |
| `invalid_input` | `invalid_station_term` | The site's station term is `null`. |
| `out_of_scope` | `unknown_depth` | The depth is `null`. |
| `out_of_scope` | `unknown_magnitude` | The magnitude is `null`. |
| `out_of_scope` | `non_positive_magnitude` | The magnitude is at or below 0. |
| `out_of_scope` | `out_of_scope` | Another reason, added in a later version. |

The status and reason for each site are determined in the following order:

1. If the site has an invalid value, its status is `invalid_input`, even when
   the request is out of scope, and whether or not the model uses that value.
   The latitude, longitude, ARV, and station term are checked in this order,
   and `reason` names the first invalid one.
2. Otherwise, if the request is out of scope, the site's status is
   `out_of_scope`. All such sites have the same reason: the first applicable
   one among `unknown_depth`, `unknown_magnitude`, and
   `non_positive_magnitude`, in that order.
3. Otherwise, the site's status is `ok` and `reason` is omitted.

### Error responses

```json
{"id":7,"error":{"code":"invalid_hypocenter_depth","message":"the hypocenter depth must be finite and at least 0, or NaN if unknown"}}
```

The response has `id` if the line is a JSON object containing an `id`, with
two exceptions. A `request_too_large` response has no `id`, because oversized
lines are not parsed as JSON. If the JSON text of an `id` contains a raw
carriage return between tokens, as in `[1,<CR>2]`, the request is rejected
with `invalid_request`, and the response omits `id` to stay on a single line.
(A raw carriage return inside a JSON string is not valid JSON and results in
an `invalid_json` error.)

`message` is an English description for people; programs should look at
`code`.

| `code` | When |
|---|---|
| `invalid_json` | The line contains invalid UTF-8, a JSON syntax error, or a number outside the supported range. |
| `invalid_request` | The line is valid JSON but not a valid request: a non-object value, a missing or unknown key, a value of the wrong type, or a raw carriage return between tokens in the JSON text of `id`. |
| `request_too_large` | The line is longer than 16 MiB. |
| `invalid_hypocenter_latitude` | The hypocenter's latitude is `null` or not within -90 to 90. |
| `invalid_hypocenter_longitude` | The hypocenter's longitude is `null` or not within -180 to 180. |
| `invalid_hypocenter_depth` | The depth is negative. |
| `invalid_hypocenter_magnitude` | The magnitude is positive infinity. A request cannot give it, as `1e400` is out of range, but the code is reserved so that the codes match the library's errors. |
| `invalid_offset` | The offset is `null`. |
| `invalid_input` | Another invalid input, added in a later version. |

### Standard error

Standard error is a log for people, not part of the protocol. `predict`
writes `shindo-est: loaded model <model_id> from <path>` after loading the
model file, and `shindo-est: line <n>: <code>: <message>` for each error
response, where `<n>` counts the lines of standard input from 1, including
skipped ones. Control characters in the message, such as a line break from a
key of the request, are escaped as `\n` and the like, so that each entry
stays on one line. A failure to write to standard error does not stop the
responses.

If standard output is closed, `predict` stops and exits with code 0. If
reading from standard input or writing to standard output fails for any
other reason, it exits with code 1.
