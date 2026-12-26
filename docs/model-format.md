# Model file format

A model file holds everything shindo-est needs to predict intensities: a
manifest, the felt classifier and the intensity regressor (two LightGBM
forests), and the Kuril and Izu-Bonin Slab2 grids of the Pacific slab. Layout
version 2 also includes a table of station terms. A station term estimates the
typical difference between the instrumental intensity at a station and the
intensity expected there from observations at nearby stations. A positive value
means that the station typically records a higher intensity than expected. This
document specifies layout versions 1 and 2 for implementations in any language.

Only the following combinations of layout version, `feature_version`, and site
input are valid:

| Layout version | `feature_version` | Site input | Station term section |
|---|---|---|---|
| 1 | 1 | Site amplification factor (ARV) | No |
| 2 | 2 | Station term | Yes |

All integers are little-endian and unsigned unless noted. `f64` is an IEEE 754
binary64 value in little-endian byte order, and `i32` is a little-endian
two's complement integer. Every `f64` is stored bit for bit, including the
sign of zero and the payload of NaN.

## Layout

| Offset | Size | Content |
|---|---|---|
| 0 | 8 | Magic: the bytes `89 53 48 45 0D 0A 1A 0A` |
| 8 | 4 | Layout version (`u32`), 1 or 2 |
| 12 | | Five sections in layout 1 or six in layout 2, in the order below |
| end - 32 | 32 | SHA-256 of every byte before it |

As in PNG, the magic bytes help detect common forms of file corruption: the
first byte has its high bit set, so a 7-bit transfer changes it; the CR LF and
the LF detect line-ending conversion in either direction; and the 0x1A byte
(Control-Z) stops the display of the file under MS-DOS.

Each section has this structure:

| Size | Content |
|---|---|
| 4 | Name, four ASCII letters |
| 8 | Length of the content in bytes (`u64`) |
| length | Content |

| Order | Name | Content |
|---|---|---|
| 1 | `MNFT` | The manifest, as UTF-8 text |
| 2 | `CLSF` | The felt classifier, as a forest section |
| 3 | `RGSR` | The intensity regressor, as a forest section |
| 4 | `SLBK` | The Kuril grid, as a grid section |
| 5 | `SLBI` | The Izu-Bonin grid, as a grid section |
| 6 | `STTM` | The station terms, as a station term section; layout 2 only |

Writers must not write anything beyond what this document describes. With the
manifest in its canonical form and every `f64` stored bit for bit, the same
manifest, models, grids, and (in layout 2) table of station terms always give
the same bytes.

## Manifest

The manifest consists of `key=value` lines. Each key other than `source` appears
exactly once, except that `station_term_source` appears only with
`feature_version` 2; `source` may appear any number of times, and its lines
keep their order. A value must not be empty or contain a control character.

| Key | Value |
|---|---|
| `model_id` | Identifier of the models |
| `feature_version` | Version of the feature computation (`u32`), 1 or 2 |
| `feature_names` | The feature names, separated by single spaces |
| `hurdle_felt_probability` | Lowest felt probability at which a site counts as felt, strictly between 0 and 1 |
| `hurdle_felt_floor` | Lowest instrumental intensity of a felt site |
| `hurdle_unfelt_ceiling` | Highest instrumental intensity of an unfelt site, below the felt floor |
| `hurdle_logit_per_intensity` | Amount the classifier's logit rises for each unit of intensity offset, at least 0 |
| `arv_source` | Where the ARVs used in training came from |
| `station_term_source` | Where the station terms in the file came from; required with `feature_version` 2, and an unknown key with any other |
| `training_period` | The period of the training data |
| `training_conditions` | How the training rows were selected |
| `source` | A data source or credit; optional and repeatable |

The four hurdle values are decimal numbers and must be finite.

A value of `arv_source` that starts with `none` (in lowercase) indicates that
the models do not use ARV. For such models, any finite, positive ARV gives the
same predictions. With `feature_version` 1, these models were trained with an
ARV of 1.0 at every site. With `feature_version` 2, the value of `arv_source`
must start with `none` because no feature is computed from the ARV. The library
does not use `arv_source` in predictions and does not check this rule.

Readers skip empty lines, ignore a leading byte order mark, accept CR LF line
endings, and accept the keys in any order. They parse numbers in these
notations, in ASCII and without spaces:

- `feature_version`: decimal digits, optionally after a `+` (`2`, `+02`, but
  not `2.0`);
- a hurdle value: an optional sign, one or more decimal digits with an optional
  point before, between, or after them, and an optional exponent. The exponent
  consists of `e` or `E` followed by an optional sign and decimal digits.
  Examples of hurdle values are `.5`, `5.`, and `+1E-2`. The hurdle value is
  rounded to the nearest binary64 value, ties to even. Readers also parse `inf`,
  `infinity`, and `nan` in any letter case, with an optional sign. Item 12 under
  [Checks and limits](#checks-and-limits) rejects these and any value that
  rounds to infinity.

Writers use the canonical form:

- the keys in the order of the table above, `source` lines last;
- every line ending in LF, with no empty lines and no byte order mark;
- `feature_version` as a decimal integer without a sign or leading zeros;
- each hurdle value written with the fewest digits that read back to the same
  value: in plain notation with at least one digit after the point (`0.35`,
  `1.0`, `0.0001`) when it is 0 or its magnitude is at least 1e-4 and below
  1e16, and otherwise in scientific notation with a lowercase `e` and no `+`
  (`9.9e-5`, `2.5e16`). In scientific notation, there is a single digit before
  the point, the point is omitted if no digits follow it, and the exponent has
  no leading zeros (`1e-5`, not `1.0e-05`). If several decimals with the fewest
  digits read back to the same value, writers use the one closest to that
  value. If two are equally close, they use the one with the larger magnitude.
  Negative zero is `-0.0`.

`feature_names` must be 14 names in a fixed order. With `feature_version` 1,
they are:

```text
mj depth qlat qlon slat slon log_hypo epi az_sin az_cos log_arv slab_top updip path_frac
```

With `feature_version` 2, they are:

```text
mj depth qlat qlon slat slon log_hypo epi az_sin az_cos station_term slab_top updip path_frac
```

The versions differ only in column 10, counting from 0, which is computed from
the site input. In version 1, the column is the base-10 logarithm of the site's
ARV. In version 2, it is the station term itself, without a logarithm, and 0 at
a site whose station term is unknown. The other 13 columns are computed in the
same way.

Each `feature_version` identifies one way of computing the features. Any change
that alters a feature value requires a new version. A reader rejects a model
file whose `feature_version` it does not support, because its models were
trained on features computed differently.

## Forest section

| Size | Content |
|---|---|
| 1 | Objective: 0 for regression, 1 for binary classification |
| 4 | Number of features (`u32`) |
| 4 | Number of trees (`u32`) |
| | The trees, one after another |

Each tree with `L` leaves has this structure:

| Count | Type | Content |
|---|---|---|
| 1 | `u32` | `L`, the number of leaves |
| `L - 1` | `u32` | Feature index of each split |
| `L - 1` | `f64` | Threshold of each split |
| `L - 1` | `u8` | Decision type of each split |
| `L - 1` | `i32` | Left child of each split |
| `L - 1` | `i32` | Right child of each split |
| `L` | `f64` | Value of each leaf |

The arrays are LightGBM's arrays for the tree, as in its model text. A tree
with one leaf has empty split arrays. A nonnegative child is the index of a
split, which must come after its parent; a negative child `c` is leaf
`-c - 1`. In a decision type, bit 0 marks a categorical split, which is not
supported; bit 1 sends missing values to the left; bits 2 and 3 are the
missing type: 0 for none, 1 for zero, 2 for NaN. A reader rejects a decision
type that sets any of bits 4 to 7, which are unused, or has missing type 3,
which is not defined.

The classifier must have objective 1 and the regressor objective 0. The
forests take the features in the order of `feature_names`, so the number of
features is 14.

Before evaluating the trees, a reader rounds every feature to binary32, because
the models were trained on binary32 features. It then treats a value whose
magnitude is at most the binary32 value nearest to 1e-35 as 0. The thresholds
and leaf values are not rounded.

## Grid section

| Count | Type | Content |
|---|---|---|
| 1 | `u32` | `R`, the number of rows (latitudes) |
| 1 | `u32` | `C`, the number of columns (longitudes) |
| `R` | `f64` | Latitude of each row in degrees, south to north |
| `C` | `f64` | Longitude of each column in degrees, west to east |
| `R x C` | `f64` | Depth of the slab top in km, positive down |
| `R x C` | `f64` | Thickness of the slab in km |

The depth and thickness are row-major: the node of row `i` and column `j` is
at index `i x C + j`. A node without a value is NaN; any NaN is accepted, and
its bits are kept like those of any other `f64`. The dip of the slab is not
stored; readers compute it from the depths.

Each axis increases from its first value in steps of 0.05 degrees: value `k`
is the first value plus `k` times 0.05, within one millionth of the
spacing. Latitudes lie within -90 to 90 and longitudes within -180 to 360,
and both are finite.

## Station term section

| Size | Content |
|---|---|
| 4 | Number of rows (`u32`), 1 to 65,536 |
| | The rows, one after another |

Each row has this structure:

| Size | Content |
|---|---|
| 1 | `N`, the length of the station number (`u8`), 1 to 32 |
| `N` | Station number, in ASCII alphanumeric characters |
| 8 | Station term (`f64`), finite |

A station number is a string, not an integer: `0990003` and `990003` are
different station numbers. Station numbers are case-sensitive. The rows are in
strictly ascending lexicographic order of the bytes of their station numbers, so
no number appears twice. A lookup for a station number that is not in the table
gives 0.

## Checks and limits

A reader checks, in this order:

1. The file starts with the magic. A file shorter than 8 bytes does not.
2. The file has at least 44 bytes (the magic, the version, and the checksum).
3. The layout version is 1 or 2.
4. The SHA-256 at the end matches the bytes before it.
5. Each section, as it is read in the order above, has the expected name, its
   length fits in the bytes left, and its content is parsed exactly: no bytes
   are left over, and none past its end are read. The manifest is read first,
   and items 6 and 7 are checked before any other section is read.
6. The manifest has at most 65,536 bytes and is valid UTF-8. If its first
   `feature_version` line specifies a valid `u32` other than 1 or 2, the reader
   rejects the file and reports that version, even if the rest of the manifest
   violates the rules above. Otherwise, the manifest follows the rules in
   [Manifest](#manifest) that apply to readers. For the hurdle values, the
   reader checks only the notation at this stage (item 12 checks the values).
   The manifest also lists the 14 feature names in the order given above for its
   `feature_version`. The canonical form of the manifest has at most 65,536
   bytes.
7. The layout version is the one for the `feature_version`.
8. Each forest: an objective of 0 or 1, a declared tree count of 1 to 65,536,
   exactly that many trees within the section, 1 to 131,072 leaves per tree,
   finite leaf values, no NaN thresholds, no categorical splits or unknown
   decision types, children as described, feature indices below the number of
   features, and a feature count of 14.
9. Each grid: at least 2 rows and 2 columns, at most 4,000,000 nodes, and axes
   as described.
10. In layout 2, the station terms: 1 to 65,536 rows, all within the section,
    and station numbers and station terms as described.
11. No bytes follow the last section before the checksum.
12. The classifier has objective 1, and the regressor has objective 0. The
    hurdle values are finite and satisfy the bounds in the manifest table.

A writer must not write a file that a reader would reject: in particular, no
manifest of more than 65,536 bytes in canonical form, no forest with more
than 65,536 trees, no tree with more than 131,072 leaves, no grid with more
than 4,000,000 nodes, and no station term table that is empty or has more than
65,536 rows.

## Versions

The layout version (offset 8) changes when the layout of the file changes. A
reader rejects any layout version it does not support. Layout 2 adds the `STTM`
section to layout 1 and changes nothing else. A model file with
`feature_version` 1 still has layout 1, so readers that support only layout 1
can read it.

`feature_version` in the manifest changes when the way features are computed
changes. Such a change may add manifest keys, as version 2 adds
`station_term_source`. It requires a new layout version only when it also
changes the layout of the file, as version 2 does. A reader rejects a model file
whose `feature_version` it does not support and reports the unsupported version,
even if the manifest has unrecognized keys. Any other change to the set of
manifest keys requires a new layout version.
