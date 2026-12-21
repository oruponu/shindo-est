//! Model files: the models and the data they need, in one binary file.

use std::fmt;
use std::io;
use std::str;

use sha2::{Digest, Sha256};

use crate::bundle::codec::{Reader, Writer};
use crate::features::SiteInput;
use crate::manifest::{self, Manifest, ManifestError};
use crate::model::{Model, ModelError, Objective};
use crate::predict::{self, Predictor};
use crate::slab::{SlabGeometry, SlabGrid};
use crate::station_terms::StationTerms;

mod codec;
mod forest_section;
mod grid_section;
mod station_terms_section;

/// The first bytes of every model file. As in PNG, the first byte has its
/// high bit set, so that a 7-bit transfer changes it; CR LF and LF change
/// under line-ending conversion; and 0x1A stops a text display.
pub const MAGIC: [u8; 8] = *b"\x89SHE\r\n\x1a\n";

/// The layout version of model files whose models take the ARV.
const ARV_LAYOUT: u32 = 1;

/// The layout version of model files whose models take the station term, which
/// adds the table of station terms.
const STATION_TERM_LAYOUT: u32 = 2;

/// Most bytes the manifest may take in a model file.
const MAX_MANIFEST_BYTES: usize = 65_536;

/// Bytes of the SHA-256 checksum that ends a model file.
const CHECKSUM_BYTES: usize = 32;

/// Bytes of the magic and the layout version.
const HEADER_BYTES: usize = 12;

/// Bytes of a section name.
const TAG_BYTES: usize = 4;

/// The names of the sections, in the order a model file has them.
mod tags {
    pub(super) const MANIFEST: &str = "MNFT";
    pub(super) const CLASSIFIER: &str = "CLSF";
    pub(super) const REGRESSOR: &str = "RGSR";
    pub(super) const KURIL: &str = "SLBK";
    pub(super) const IZU_BONIN: &str = "SLBI";
    pub(super) const STATION_TERMS: &str = "STTM";
}

/// An error in the bytes of a model file, or in the parts given to make one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[non_exhaustive]
pub enum FormatError {
    /// The bytes do not start with [`MAGIC`].
    NotAModelFile,
    /// The file has a layout version other than 1 and 2.
    UnsupportedVersion {
        /// The version read from the file.
        found: u32,
    },
    /// The checksum at the end does not match the bytes before it.
    ChecksumMismatch,
    /// Another section is where a section should be.
    WrongSection {
        /// The name of the section that should be there.
        expected: &'static str,
    },
    /// The manifest is not UTF-8.
    ManifestNotUtf8,
    /// The manifest is invalid.
    Manifest(ManifestError),
    /// The models take features of a version that no [`SiteInput`] has.
    FeatureVersion {
        /// The version in the manifest.
        found: u32,
    },
    /// The feature names in the manifest are not those of its feature version
    /// in their order.
    FeatureNames,
    /// The layout version is not the one for the manifest's feature version:
    /// 1 for [`SiteInput::Arv`] and 2 for [`SiteInput::StationTerm`].
    LayoutMismatch {
        /// The layout version read from the file.
        layout: u32,
        /// The feature version in the manifest.
        feature_version: u32,
    },
    /// Models that take the station term came without a table of station terms,
    /// or other models came with one.
    StationTermsMismatch,
    /// The bytes end before a value they promise.
    Truncated,
    /// Bytes follow where a part of the file should end.
    TrailingBytes,
    /// A count is larger than model files allow.
    LimitExceeded {
        /// What was counted.
        what: &'static str,
    },
    /// The code of a model's objective is not one model files have.
    InvalidObjective {
        /// The objective code read from the file.
        code: u8,
    },
    /// A model in the file is invalid.
    Model(ModelError),
    /// A slab grid in the file is invalid: too small, or with an axis off the
    /// 0.05 degree grid or out of range.
    InvalidGrid,
    /// The table of station terms in the file is invalid: without rows, with
    /// station numbers that are malformed or do not ascend, or with a term
    /// that is not finite.
    InvalidStationTerms,
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAModelFile => f.write_str("the bytes are not a model file"),
            Self::UnsupportedVersion { found } => write!(
                f,
                "the model file has layout version {found}, not {ARV_LAYOUT} or \
                 {STATION_TERM_LAYOUT}"
            ),
            Self::ChecksumMismatch => f.write_str("the model file does not match its checksum"),
            Self::WrongSection { expected } => {
                write!(
                    f,
                    "the model file has another section where {expected} should be"
                )
            }
            Self::ManifestNotUtf8 => f.write_str("the manifest of the model file is not UTF-8"),
            // The manifest error is the source, so it is not repeated here.
            Self::Manifest(_) => f.write_str("the model file has an invalid manifest"),
            Self::FeatureVersion { found } => write!(
                f,
                "the models take features of version {found}, not {} or {}",
                SiteInput::Arv.feature_version(),
                SiteInput::StationTerm.feature_version()
            ),
            Self::FeatureNames => {
                f.write_str("the manifest names other features than its feature version has")
            }
            Self::LayoutMismatch {
                layout,
                feature_version,
            } => write!(
                f,
                "the model file has layout version {layout}, which is not for features of \
                 version {feature_version}"
            ),
            Self::StationTermsMismatch => f.write_str(
                "a station term table is needed for models that take the station term, and only \
                 for them",
            ),
            Self::Truncated => f.write_str("the model file ends too early"),
            Self::TrailingBytes => {
                f.write_str("the model file has extra bytes at the end of a part")
            }
            Self::LimitExceeded { what } => write!(f, "the model file has too many {what}"),
            Self::InvalidObjective { code } => {
                write!(f, "the model file has an unknown objective code {code}")
            }
            // The model error is the source, so it is not repeated here.
            Self::Model(_) => f.write_str("the model file has an invalid model"),
            Self::InvalidGrid => f.write_str("the model file has an invalid slab grid"),
            Self::InvalidStationTerms => {
                f.write_str("the model file has an invalid station term table")
            }
        }
    }
}

impl std::error::Error for FormatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Manifest(error) => Some(error),
            Self::Model(error) => Some(error),
            _ => None,
        }
    }
}

/// An error from [`ModelBundle::read`]. It displays as the error it holds,
/// whose source is its own.
#[derive(Debug)]
#[must_use]
#[non_exhaustive]
pub enum ReadError {
    /// Reading failed.
    Io(io::Error),
    /// The bytes read are not a valid model file.
    Format(FormatError),
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::Format(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => error.source(),
            Self::Format(error) => error.source(),
        }
    }
}

/// A model file: the manifest, the felt classifier, the intensity regressor,
/// the two slab grids, and the station terms if the models take them, checked
/// so that they predict together.
///
/// # Examples
///
/// ```
/// use shindo_est::{
///     Hypocenter, Manifest, ModelBundle, Options, PointStatus, Site, SiteInput, SlabGeometry,
///     SlabGrid, lightgbm_text,
/// };
///
/// // A one-tree model in LightGBM's text format that always gives `leaf`.
/// fn model(objective: &str, leaf: f64) -> String {
///     format!(
///         "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=13\n\
///          objective={objective}\nfeature_names={}\n\nTree=0\nnum_leaves=1\nnum_cat=0\n\
///          is_linear=0\nsplit_feature=\nthreshold=\ndecision_type=\nleft_child=\n\
///          right_child=\nleaf_value={leaf}\nshrinkage=1\n\n\nend of trees\n",
///         SiteInput::Arv.feature_names().join(" ")
///     )
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let manifest = Manifest::parse(&format!(
///     "model_id=example\nfeature_version=1\nfeature_names={}\n\
///      hurdle_felt_probability=0.35\nhurdle_felt_floor=0.5\nhurdle_unfelt_ceiling=0.49\n\
///      hurdle_logit_per_intensity=1.5\narv_source=Example ARVs\n\
///      training_period=2004-01-01 to 2016-12-31\ntraining_conditions=None\n",
///     SiteInput::Arv.feature_names().join(" ")
/// ))?;
/// let classifier = lightgbm_text::parse(&model("binary sigmoid:1", 2.0))?;
/// let regressor = lightgbm_text::parse(&model("regression", 3.1))?;
/// let grid = "140,35,100,50\n140.05,35,100,50\n140,35.05,100,50\n140.05,35.05,100,50";
/// let slabs = SlabGeometry::new(SlabGrid::parse(grid)?, SlabGrid::parse(grid)?);
/// let bytes = ModelBundle::new(manifest, classifier, regressor, slabs, None)?.to_bytes();
///
/// let bundle = ModelBundle::from_bytes(&bytes)?;
/// let hypocenter = Hypocenter {
///     latitude: 36.0,
///     longitude: 140.0,
///     depth: 10.0,
///     magnitude: 6.0,
/// };
/// let sites = [Site {
///     latitude: 35.7,
///     longitude: 139.8,
///     arv: 1.2,
///     station_term: 0.0,
/// }];
/// let results = bundle
///     .predictor()
///     .predict(&hypocenter, &sites, &Options::default())?;
/// assert_eq!(results[0].status, PointStatus::Ok);
/// assert_eq!(results[0].instrumental, 3.1);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct ModelBundle {
    manifest: Manifest,
    predictor: Predictor,
    // `Some` exactly when the models take the station term.
    station_terms: Option<StationTerms>,
}

impl ModelBundle {
    /// Puts the models together under their manifest, with `station_terms` for
    /// models that take the station term.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FeatureVersion`] when no [`SiteInput`] has the
    /// manifest's feature version, [`FormatError::FeatureNames`] when its
    /// feature names are not those of that version in their order,
    /// [`FormatError::StationTermsMismatch`] when `station_terms` is missing in
    /// the version of [`SiteInput::StationTerm`] or given in another,
    /// [`FormatError::LimitExceeded`] when the manifest, a forest, or a tree is
    /// too large for a model file to read back, and [`FormatError::Model`] with
    /// [`ModelError::WrongFeatures`] when a model does not take the features of
    /// the manifest, or with the error of [`Predictor::new`].
    pub fn new(
        manifest: Manifest,
        classifier: Model,
        regressor: Model,
        slabs: SlabGeometry,
        station_terms: Option<StationTerms>,
    ) -> Result<Self, FormatError> {
        let site_input = check_manifest(&manifest)?;
        if station_terms.is_some() != (site_input == SiteInput::StationTerm) {
            return Err(FormatError::StationTermsMismatch);
        }
        // Only the forests need a check here: `SlabGrid::parse` and
        // `StationTerms::parse` hold the other parts to the limits that reading
        // their sections applies.
        for model in [&classifier, &regressor] {
            let trees = model.forest().trees();
            if trees.len() > forest_section::MAX_TREES {
                return Err(FormatError::LimitExceeded {
                    what: "trees in a forest",
                });
            }
            if trees
                .iter()
                .any(|tree| tree.leaf_count() > forest_section::MAX_LEAVES)
            {
                return Err(FormatError::LimitExceeded {
                    what: "leaves in a tree",
                });
            }
        }
        // The predictor follows the models' own feature names, which a file
        // does not keep, so they are held to the manifest first.
        predict::check_model(&classifier, Objective::Binary, site_input)
            .map_err(FormatError::Model)?;
        predict::check_model(&regressor, Objective::Regression, site_input)
            .map_err(FormatError::Model)?;
        let hurdle = manifest.hurdle();
        let predictor =
            Predictor::new(classifier, regressor, slabs, hurdle).map_err(FormatError::Model)?;
        Ok(Self {
            manifest,
            predictor,
            station_terms,
        })
    }

    /// Reads a model file that [`ModelBundle::to_bytes`] wrote.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::NotAModelFile`] when the bytes do not start
    /// with [`MAGIC`], [`FormatError::UnsupportedVersion`] when the layout
    /// version is neither 1 nor 2, [`FormatError::ChecksumMismatch`] when the
    /// bytes do not match their checksum, [`FormatError::LayoutMismatch`] when
    /// the layout version is not the one for the manifest's feature version,
    /// another [`FormatError`] when a section is missing, out of order, or
    /// invalid, and the errors of [`ModelBundle::new`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        if !bytes.starts_with(&MAGIC) {
            return Err(FormatError::NotAModelFile);
        }
        if bytes.len() < HEADER_BYTES + CHECKSUM_BYTES {
            return Err(FormatError::Truncated);
        }
        let (body, checksum) = bytes.split_at(bytes.len() - CHECKSUM_BYTES);
        let mut reader = Reader::new(&body[MAGIC.len()..]);
        let layout = reader.u32()?;
        if ![ARV_LAYOUT, STATION_TERM_LAYOUT].contains(&layout) {
            return Err(FormatError::UnsupportedVersion { found: layout });
        }
        if Sha256::digest(body).as_slice() != checksum {
            return Err(FormatError::ChecksumMismatch);
        }

        let manifest = read_section(&mut reader, tags::MANIFEST, read_manifest)?;
        // Checked before the models are read, so that a file for other
        // features is rejected as such.
        let site_input = check_manifest(&manifest)?;
        if layout != layout_version(site_input) {
            return Err(FormatError::LayoutMismatch {
                layout,
                feature_version: manifest.feature_version(),
            });
        }
        let names = manifest.feature_names();
        let classifier = read_section(&mut reader, tags::CLASSIFIER, |section| {
            forest_section::read(section, names.to_vec())
        })?;
        let regressor = read_section(&mut reader, tags::REGRESSOR, |section| {
            forest_section::read(section, names.to_vec())
        })?;
        let kuril = read_section(&mut reader, tags::KURIL, grid_section::read)?;
        let izu_bonin = read_section(&mut reader, tags::IZU_BONIN, grid_section::read)?;
        let station_terms = match site_input {
            SiteInput::Arv => None,
            SiteInput::StationTerm => Some(read_section(
                &mut reader,
                tags::STATION_TERMS,
                station_terms_section::read,
            )?),
        };
        reader.finish()?;
        Self::new(
            manifest,
            classifier,
            regressor,
            SlabGeometry::new(kuril, izu_bonin),
            station_terms,
        )
    }

    /// Reads a model file from `reader`, as [`ModelBundle::from_bytes`] does
    /// from bytes. Reads the first bytes alone and stops if they are not
    /// [`MAGIC`], so that a large file of another kind is not read whole.
    ///
    /// # Errors
    ///
    /// Returns [`ReadError::Io`] when reading fails, and
    /// [`ReadError::Format`] with [`FormatError::NotAModelFile`] when the
    /// reader ends before the magic or gives other bytes, or with the error
    /// of [`ModelBundle::from_bytes`].
    pub fn read(mut reader: impl io::Read) -> Result<Self, ReadError> {
        let mut magic = [0; MAGIC.len()];
        match reader.read_exact(&mut magic) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                return Err(ReadError::Format(FormatError::NotAModelFile));
            }
            Err(error) => return Err(ReadError::Io(error)),
        }
        if magic != MAGIC {
            return Err(ReadError::Format(FormatError::NotAModelFile));
        }
        let mut bytes = magic.to_vec();
        reader.read_to_end(&mut bytes).map_err(ReadError::Io)?;
        Self::from_bytes(&bytes).map_err(ReadError::Format)
    }

    /// Writes the model file, the same bytes every time for the same bundle.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let predictor = &self.predictor;
        let mut writer = Writer::new();
        writer.bytes(&MAGIC);
        writer.u32(layout_version(self.site_input()));
        write_section(&mut writer, tags::MANIFEST, |section| {
            section.bytes(self.manifest.to_string().as_bytes());
        });
        write_section(&mut writer, tags::CLASSIFIER, |section| {
            forest_section::write(section, Objective::Binary, predictor.classifier());
        });
        write_section(&mut writer, tags::REGRESSOR, |section| {
            forest_section::write(section, Objective::Regression, predictor.regressor());
        });
        write_grid_section(&mut writer, tags::KURIL, predictor.slabs().kuril());
        write_grid_section(&mut writer, tags::IZU_BONIN, predictor.slabs().izu_bonin());
        if let Some(terms) = &self.station_terms {
            write_section(&mut writer, tags::STATION_TERMS, |section| {
                station_terms_section::write(section, terms);
            });
        }
        let mut bytes = writer.into_bytes();
        let checksum = Sha256::digest(&bytes);
        bytes.extend_from_slice(&checksum);
        bytes
    }

    /// Returns the manifest.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Returns the predictor the models make.
    #[must_use]
    pub fn predictor(&self) -> &Predictor {
        &self.predictor
    }

    /// Returns which value of a site the models take.
    #[must_use]
    pub fn site_input(&self) -> SiteInput {
        self.predictor.site_input()
    }

    /// Returns the table of station terms, or `None` when the models do not
    /// take the station term.
    #[must_use]
    pub fn station_terms(&self) -> Option<&StationTerms> {
        self.station_terms.as_ref()
    }

    /// Returns the station term of the station with exactly this number, or 0
    /// when the table does not have it or the models do not take the station
    /// term.
    #[must_use]
    pub fn station_term(&self, number: &str) -> f64 {
        self.station_terms
            .as_ref()
            .and_then(|terms| terms.get(number))
            .unwrap_or(0.0)
    }
}

/// Returns the layout version of a file whose models take `site_input`.
const fn layout_version(site_input: SiteInput) -> u32 {
    match site_input {
        SiteInput::Arv => ARV_LAYOUT,
        SiteInput::StationTerm => STATION_TERM_LAYOUT,
    }
}

/// Checks what the manifest alone decides: that this library computes its
/// feature version, that the feature names are those of the version, and that
/// the manifest fits in a model file. Returns the site input of the version.
fn check_manifest(manifest: &Manifest) -> Result<SiteInput, FormatError> {
    let version = manifest.feature_version();
    let Some(site_input) = SiteInput::from_feature_version(version) else {
        return Err(FormatError::FeatureVersion { found: version });
    };
    let names = manifest.feature_names().iter().map(String::as_str);
    if !names.eq(site_input.feature_names()) {
        return Err(FormatError::FeatureNames);
    }
    if manifest.to_string().len() > MAX_MANIFEST_BYTES {
        return Err(FormatError::LimitExceeded {
            what: "bytes in the manifest",
        });
    }
    Ok(site_input)
}

/// Reads the section named `tag` with `read`, which must use all of it.
fn read_section<T>(
    reader: &mut Reader<'_>,
    tag: &'static str,
    read: impl FnOnce(&mut Reader<'_>) -> Result<T, FormatError>,
) -> Result<T, FormatError> {
    if reader.bytes(TAG_BYTES)? != tag.as_bytes() {
        return Err(FormatError::WrongSection { expected: tag });
    }
    let length = codec::to_usize(reader.u64()?)?;
    let mut section = Reader::new(reader.bytes(length)?);
    let value = read(&mut section)?;
    section.finish()?;
    Ok(value)
}

/// Reads the manifest from the rest of its section.
fn read_manifest(section: &mut Reader<'_>) -> Result<Manifest, FormatError> {
    if section.remaining() > MAX_MANIFEST_BYTES {
        return Err(FormatError::LimitExceeded {
            what: "bytes in the manifest",
        });
    }
    let bytes = section.bytes(section.remaining())?;
    let text = str::from_utf8(bytes).map_err(|_| FormatError::ManifestNotUtf8)?;
    Manifest::parse(text).map_err(|error| match manifest::stated_feature_version(text) {
        // Features of an unknown version may come with keys or values this
        // library cannot read, so the version is what the error names.
        Some(found) if SiteInput::from_feature_version(found).is_none() => {
            FormatError::FeatureVersion { found }
        }
        _ => FormatError::Manifest(error),
    })
}

/// Writes a section named `tag` with what `write` writes.
///
/// # Panics
///
/// Panics if the section is longer than `u64` can count.
fn write_section(writer: &mut Writer, tag: &str, write: impl FnOnce(&mut Writer)) {
    let mut section = Writer::new();
    write(&mut section);
    let content = section.into_bytes();
    writer.bytes(tag.as_bytes());
    writer.u64(u64::try_from(content.len()).expect("a section length should fit in u64"));
    writer.bytes(&content);
}

/// Writes a section named `tag` that holds `grid`.
fn write_grid_section(writer: &mut Writer, tag: &str, grid: &SlabGrid) {
    write_section(writer, tag, |section| grid_section::write(section, grid));
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::io;
    use std::ops::Range;

    use super::*;
    use crate::features::FEATURE_COUNT;
    use crate::forest::{Forest, Tree};
    use crate::input::{Hypocenter, Site};
    use crate::manifest::test_support::{CANONICAL, STATION_TERM_CANONICAL};
    use crate::predict::{Options, PointResult, test_support};
    use crate::slab;

    /// Bytes of a section length.
    const LENGTH_BYTES: usize = 8;

    /// Bytes of a section name and length, before its content.
    const SECTION_HEADER_BYTES: usize = TAG_BYTES + LENGTH_BYTES;

    const HYPOCENTER: Hypocenter = Hypocenter {
        latitude: 36.0,
        longitude: 140.0,
        depth: 10.0,
        magnitude: 6.0,
    };

    const STATION_TERMS: &str = "number,station_term\n9990002,-0.25\n9990001,0.5\n0990003,0.125\n";

    /// Returns grids of 3 x 3 nodes, so that a file stays small enough for
    /// the tests that change each of its bytes.
    fn slabs() -> SlabGeometry {
        SlabGeometry::new(
            slab::test_support::flat(35.0, 35.1, 140.0, 140.1, 300.0, 50.0),
            slab::test_support::flat(34.0, 34.1, 140.0, 140.1, 250.0, 50.0),
        )
    }

    fn manifest(text: &str) -> Manifest {
        Manifest::parse(text).expect("the manifest should be valid")
    }

    fn new_bundle(text: &str, regressor: Model) -> Result<ModelBundle, FormatError> {
        ModelBundle::new(
            manifest(text),
            test_support::classifier(),
            regressor,
            slabs(),
            None,
        )
    }

    fn bundle() -> ModelBundle {
        new_bundle(CANONICAL, test_support::regressor()).expect("the bundle should be valid")
    }

    fn station_terms(text: &str) -> StationTerms {
        StationTerms::parse(text).expect("the table should be valid")
    }

    /// Returns `model` with the feature names of a model that takes the
    /// station term.
    fn taking_station_term(model: Model) -> Model {
        let objective = model.objective();
        let names = SiteInput::StationTerm
            .feature_names()
            .map(String::from)
            .to_vec();
        Model::new(model.into_forest(), objective, names).expect("the model should be valid")
    }

    /// Returns a regressor that gives 2 where column 10 is at or below 0, and
    /// 4 above.
    fn site_value_regressor() -> Model {
        let tree = Tree::new(&[10], &[0.0], &[0], &[-1], &[-2], &[2.0, 4.0])
            .expect("the tree should be valid");
        let forest = Forest::new(FEATURE_COUNT, vec![tree]).expect("the forest should be valid");
        let names = SiteInput::Arv.feature_names().map(String::from).to_vec();
        Model::new(forest, Objective::Regression, names).expect("the model should be valid")
    }

    /// Returns a version 2 bundle with the station terms of `table`.
    fn station_term_bundle(table: &str) -> ModelBundle {
        ModelBundle::new(
            manifest(STATION_TERM_CANONICAL),
            taking_station_term(test_support::classifier()),
            taking_station_term(site_value_regressor()),
            slabs(),
            Some(station_terms(table)),
        )
        .expect("the bundle should be valid")
    }

    /// Returns `bytes` with the layout version replaced, sealed again.
    fn with_layout(bytes: &[u8], layout: u32) -> Vec<u8> {
        let mut body = body(bytes);
        body[MAGIC.len()..HEADER_BYTES].copy_from_slice(&layout.to_le_bytes());
        seal(&body)
    }

    /// Returns a model of one tree with `leaves` leaves: a chain of splits on
    /// mj, each sending rows below its threshold to a leaf of its own.
    fn chain(leaves: usize, objective: Objective) -> Model {
        let node_count = leaves - 1;
        let splits = i32::try_from(node_count).expect("the splits should fit in i32");
        let left_child: Vec<i32> = (0..splits).map(|node| !node).collect();
        let right_child: Vec<i32> = (1..=splits)
            .map(|next| if next < splits { next } else { !next })
            .collect();
        let threshold: Vec<f64> = (0..splits).map(f64::from).collect();
        let tree = Tree::new(
            &vec![0; node_count],
            &threshold,
            &vec![0; node_count],
            &left_child,
            &right_child,
            &vec![0.0; leaves],
        )
        .expect("the tree should be valid");
        let forest = Forest::new(FEATURE_COUNT, vec![tree]).expect("the forest should be valid");
        let names = SiteInput::Arv.feature_names().map(String::from).to_vec();
        Model::new(forest, objective, names).expect("the model should be valid")
    }

    /// Returns a model of `trees` trees, each a single leaf.
    fn one_leaf_trees(trees: usize, objective: Objective) -> Model {
        let tree =
            Tree::new(&[], &[], &[], &[], &[], &[0.0]).expect("a one-leaf tree should be valid");
        let forest =
            Forest::new(FEATURE_COUNT, vec![tree; trees]).expect("the forest should be valid");
        let names = SiteInput::Arv.feature_names().map(String::from).to_vec();
        Model::new(forest, objective, names).expect("the model should be valid")
    }

    fn read_error(bytes: &[u8]) -> FormatError {
        ModelBundle::from_bytes(bytes).expect_err("the file should be rejected")
    }

    /// Returns the bytes before the checksum.
    fn body(bytes: &[u8]) -> Vec<u8> {
        bytes[..bytes.len() - CHECKSUM_BYTES].to_vec()
    }

    /// Appends the checksum of `body`, as a forger would.
    fn seal(body: &[u8]) -> Vec<u8> {
        let mut bytes = body.to_vec();
        bytes.extend_from_slice(&Sha256::digest(body));
        bytes
    }

    /// Returns where the content of the section named `tag` is.
    fn section_range(bytes: &[u8], tag: [u8; TAG_BYTES]) -> Range<usize> {
        let mut start = HEADER_BYTES;
        loop {
            let length_bytes: [u8; LENGTH_BYTES] = bytes
                [start + TAG_BYTES..start + SECTION_HEADER_BYTES]
                .try_into()
                .expect("a section length should have 8 bytes");
            let length = usize::try_from(u64::from_le_bytes(length_bytes))
                .expect("the section length should fit in usize");
            let content = start + SECTION_HEADER_BYTES..start + SECTION_HEADER_BYTES + length;
            if bytes[start..start + TAG_BYTES] == tag {
                return content;
            }
            start = content.end;
        }
    }

    /// Returns `bytes` with the content of the section named `tag` replaced
    /// by `content`, sealed again.
    fn with_section(bytes: &[u8], tag: [u8; TAG_BYTES], content: &[u8]) -> Vec<u8> {
        let range = section_range(bytes, tag);
        let length = u64::try_from(content.len()).expect("the length should fit in u64");
        let mut body = body(bytes);
        body.splice(
            range.start - LENGTH_BYTES..range.end,
            length
                .to_le_bytes()
                .into_iter()
                .chain(content.iter().copied()),
        );
        seal(&body)
    }

    fn assert_same_results(actual: &[PointResult], expected: &[PointResult]) {
        let bits = |result: &PointResult| {
            [result.instrumental, result.probability, result.regression].map(f64::to_bits)
        };
        assert_eq!(actual.len(), expected.len());
        let pairs = actual.iter().zip(expected);
        for (index, (actual, expected)) in pairs.enumerate() {
            assert_eq!(actual.status, expected.status, "site {index}");
            assert_eq!(bits(actual), bits(expected), "site {index}");
        }
    }

    #[test]
    fn round_trips_a_bundle() {
        let bundle = bundle();
        let bytes = bundle.to_bytes();
        let read = ModelBundle::from_bytes(&bytes).expect("the written file should be valid");

        assert_eq!(read.to_bytes(), bytes);
        assert_eq!(read.manifest(), bundle.manifest());
        // The two grids have different depths, so a swap shows.
        let (slabs, read_slabs) = (bundle.predictor().slabs(), read.predictor().slabs());
        assert_eq!(read_slabs.kuril().depth(), slabs.kuril().depth(), "Kuril");
        assert_eq!(
            read_slabs.izu_bonin().depth(),
            slabs.izu_bonin().depth(),
            "Izu-Bonin"
        );
        let sites = test_support::sites(300);
        let predict = |bundle: &ModelBundle| {
            bundle
                .predictor()
                .predict(&HYPOCENTER, &sites, &Options::default())
                .expect("the call should be valid")
        };
        assert_same_results(&predict(&read), &predict(&bundle));
    }

    #[test]
    fn round_trips_a_bundle_with_station_terms() {
        let bundle = station_term_bundle(STATION_TERMS);
        let bytes = bundle.to_bytes();
        let read = ModelBundle::from_bytes(&bytes).expect("the written file should be valid");

        assert_eq!(bytes[8..12], [2, 0, 0, 0]);
        assert_eq!(bundle.to_bytes(), bytes, "written again");
        assert_eq!(read.to_bytes(), bytes);
        assert_eq!(read.manifest(), bundle.manifest());
        assert_eq!(read.station_terms(), bundle.station_terms());
        assert_eq!(read.site_input(), SiteInput::StationTerm);

        // If column 10 held log_arv (1 for an ARV of 10), both sites would be
        // above the regressor's split.
        let sites = ["9990001", "9990002"].map(|number| Site {
            latitude: 36.0,
            longitude: 140.0,
            arv: 10.0,
            station_term: read.station_term(number),
        });
        let results = read
            .predictor()
            .predict(&HYPOCENTER, &sites, &Options::default())
            .expect("the call should be valid");
        assert_eq!(results[0].regression, 4.0);
        assert_eq!(results[1].regression, 2.0);
    }

    #[test]
    fn writes_the_canonical_form_of_another_manifest() {
        for (bundle, canonical, version) in [
            (bundle(), CANONICAL, 1),
            (
                station_term_bundle(STATION_TERMS),
                STATION_TERM_CANONICAL,
                2,
            ),
        ] {
            let (first, rest) = canonical
                .split_once('\n')
                .expect("the manifest should have lines");
            let text = format!("{rest}\n{first}\n")
                .replace(
                    &format!("feature_version={version}"),
                    &format!("feature_version=+0{version}"),
                )
                .replace("hurdle_felt_floor=0.5", "hurdle_felt_floor=.5")
                .replace('\n', "\r\n");
            let bytes = bundle.to_bytes();
            let other = with_section(&bytes, *b"MNFT", format!("\u{feff}{text}").as_bytes());
            assert_ne!(other, bytes, "version {version}");

            let read = ModelBundle::from_bytes(&other).expect("the manifest should be valid");
            assert_eq!(read.to_bytes(), bytes, "version {version}");
        }
    }

    #[test]
    fn row_order_does_not_change_the_bytes() {
        let sorted = "number,station_term\n0990003,0.125\n9990001,0.5\n9990002,-0.25\n";
        assert_eq!(
            station_term_bundle(sorted).to_bytes(),
            station_term_bundle(STATION_TERMS).to_bytes()
        );
    }

    #[test]
    fn looks_up_station_terms() {
        let bundle = station_term_bundle(STATION_TERMS);
        assert_eq!(bundle.station_term("9990001"), 0.5);
        assert_eq!(bundle.station_term("9990002"), -0.25);
        assert_eq!(
            bundle.station_term("990003").to_bits(),
            0,
            "not in the table"
        );
    }

    #[test]
    fn a_bundle_without_station_terms_gives_0() {
        let bundle = bundle();
        assert_eq!(bundle.site_input(), SiteInput::Arv);
        assert_eq!(bundle.station_terms(), None);
        assert_eq!(bundle.station_term("9990001").to_bits(), 0);
    }

    #[test]
    fn starts_with_the_magic_and_the_version() {
        let bytes = bundle().to_bytes();
        assert_eq!(bytes[0..8], MAGIC);
        assert_eq!(bytes[8..12], [1, 0, 0, 0]);
        assert_eq!(&bytes[12..16], b"MNFT");
    }

    #[test]
    fn rejects_every_truncation() {
        for bundle in [bundle(), station_term_bundle(STATION_TERMS)] {
            let site_input = bundle.site_input();
            let bytes = bundle.to_bytes();
            for length in 0..bytes.len() {
                assert!(
                    ModelBundle::from_bytes(&bytes[..length]).is_err(),
                    "{site_input:?}, {length} bytes"
                );
            }
        }
    }

    #[test]
    fn rejects_every_flipped_byte() {
        for bundle in [bundle(), station_term_bundle(STATION_TERMS)] {
            let site_input = bundle.site_input();
            let bytes = bundle.to_bytes();
            for index in 0..bytes.len() {
                let mut flipped = bytes.clone();
                flipped[index] ^= 0x01;
                assert!(
                    ModelBundle::from_bytes(&flipped).is_err(),
                    "{site_input:?}, byte {index}"
                );
            }
        }
    }

    #[test]
    fn rejects_line_ending_conversion() {
        let bytes = bundle().to_bytes();
        // The CR LF in the magic turned into LF.
        let converted = [&bytes[..4], b"\n", &bytes[6..]].concat();
        assert_eq!(read_error(&converted), FormatError::NotAModelFile);
    }

    #[test]
    fn rejects_another_layout_version() {
        let bytes = bundle().to_bytes();
        for found in [0, 3] {
            let mut other = with_layout(&bytes, found);
            assert_eq!(
                read_error(&other),
                FormatError::UnsupportedVersion { found }
            );
            let last = other.len() - 1;
            other[last] ^= 1;
            assert_eq!(
                read_error(&other),
                FormatError::UnsupportedVersion { found },
                "the version should be checked before the checksum, which may differ in another \
                 layout"
            );
        }
    }

    #[test]
    fn rejects_a_layout_of_another_feature_version() {
        let cases = [
            (bundle().to_bytes(), 2, 1),
            (station_term_bundle(STATION_TERMS).to_bytes(), 1, 2),
        ];
        for (bytes, layout, feature_version) in cases {
            let mismatch = FormatError::LayoutMismatch {
                layout,
                feature_version,
            };
            let bytes = with_layout(&bytes, layout);
            assert_eq!(read_error(&bytes), mismatch);
            assert_eq!(
                read_error(&with_section(&bytes, *b"CLSF", &[0xFF])),
                mismatch,
                "the layout should be checked before the classifier is read"
            );
        }
    }

    #[test]
    fn rejects_station_terms_that_do_not_match_the_version() {
        let with_terms = ModelBundle::new(
            manifest(CANONICAL),
            test_support::classifier(),
            test_support::regressor(),
            slabs(),
            Some(station_terms(STATION_TERMS)),
        );
        assert_eq!(
            with_terms.expect_err("the table should be rejected"),
            FormatError::StationTermsMismatch
        );
        let without_terms = ModelBundle::new(
            manifest(STATION_TERM_CANONICAL),
            taking_station_term(test_support::classifier()),
            taking_station_term(test_support::regressor()),
            slabs(),
            None,
        );
        assert_eq!(
            without_terms.expect_err("the missing table should be rejected"),
            FormatError::StationTermsMismatch
        );
    }

    #[test]
    fn requires_the_station_term_section_in_layout_2() {
        let bytes = station_term_bundle(STATION_TERMS).to_bytes();
        let start = section_range(&bytes, *b"STTM").start - SECTION_HEADER_BYTES;
        assert_eq!(read_error(&seal(&bytes[..start])), FormatError::Truncated);
        let mut body = body(&bytes);
        body[start..start + TAG_BYTES].copy_from_slice(b"SLBI");
        assert_eq!(
            read_error(&seal(&body)),
            FormatError::WrongSection { expected: "STTM" }
        );
    }

    #[test]
    fn rejects_damaged_station_terms() {
        let bytes = station_term_bundle(STATION_TERMS).to_bytes();
        let section = &bytes[section_range(&bytes, *b"STTM")];
        let with_count = |count: u32| [&count.to_le_bytes(), &section[4..]].concat();
        let cases = [
            (
                "the largest count",
                with_count(u32::MAX),
                FormatError::LimitExceeded {
                    what: "rows in the station term table",
                },
            ),
            (
                "a count of 4 for 3 rows",
                with_count(4),
                FormatError::Truncated,
            ),
            (
                "a count of 2 for 3 rows",
                with_count(2),
                FormatError::TrailingBytes,
            ),
            (
                "a count of 0",
                with_count(0),
                FormatError::InvalidStationTerms,
            ),
            (
                "an extra byte",
                [section, &[0]].concat(),
                FormatError::TrailingBytes,
            ),
        ];
        for (case, content, error) in cases {
            assert_eq!(
                read_error(&with_section(&bytes, *b"STTM", &content)),
                error,
                "{case}"
            );
        }
    }

    #[test]
    fn rejects_a_wrong_checksum() {
        let mut bytes = bundle().to_bytes();
        let manifest = section_range(&bytes, *b"MNFT");
        bytes[manifest.start] = b'n';
        assert_eq!(read_error(&bytes), FormatError::ChecksumMismatch);
    }

    #[test]
    fn rejects_sections_out_of_order() {
        let bytes = bundle().to_bytes();
        let classifier = section_range(&bytes, *b"CLSF").start - SECTION_HEADER_BYTES;
        let regressor = section_range(&bytes, *b"RGSR").start - SECTION_HEADER_BYTES;
        let mut body = body(&bytes);
        body[classifier..classifier + TAG_BYTES].copy_from_slice(b"RGSR");
        body[regressor..regressor + TAG_BYTES].copy_from_slice(b"CLSF");
        assert_eq!(
            read_error(&seal(&body)),
            FormatError::WrongSection { expected: "CLSF" }
        );
    }

    #[test]
    fn rejects_a_section_length_past_the_end() {
        let bytes = bundle().to_bytes();
        let length = section_range(&bytes, *b"MNFT").start - LENGTH_BYTES;
        let mut body = body(&bytes);
        body[length..length + LENGTH_BYTES].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(read_error(&seal(&body)), FormatError::Truncated);
    }

    #[test]
    fn rejects_bytes_after_the_last_section() {
        let mut body = body(&bundle().to_bytes());
        body.push(0);
        assert_eq!(read_error(&seal(&body)), FormatError::TrailingBytes);
    }

    #[test]
    fn rejects_an_oversized_manifest() {
        let bytes = bundle().to_bytes();
        let oversized = with_section(&bytes, *b"MNFT", &vec![b'a'; MAX_MANIFEST_BYTES + 1]);
        assert_eq!(
            read_error(&oversized),
            FormatError::LimitExceeded {
                what: "bytes in the manifest"
            }
        );
    }

    #[test]
    fn rejects_a_manifest_oversized_only_in_canonical_form() {
        // `.5` is a byte shorter than the canonical `0.5`.
        let short = CANONICAL.replace("hurdle_felt_floor=0.5", "hurdle_felt_floor=.5");
        let padding = MAX_MANIFEST_BYTES - short.len() - "source=\n".len();
        let text = format!("{short}source={}\n", "a".repeat(padding));
        assert_eq!(text.len(), MAX_MANIFEST_BYTES);
        let bytes = bundle().to_bytes();
        assert_eq!(
            read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
            FormatError::LimitExceeded {
                what: "bytes in the manifest"
            }
        );
    }

    #[test]
    fn rejects_a_manifest_that_is_not_utf8() {
        let bytes = bundle().to_bytes();
        let manifest = section_range(&bytes, *b"MNFT");
        let mut body = body(&bytes);
        body[manifest.start] = 0xFF;
        assert_eq!(read_error(&seal(&body)), FormatError::ManifestNotUtf8);
    }

    #[test]
    fn rejects_another_feature_version() {
        let text = CANONICAL.replace("feature_version=1", "feature_version=3");
        assert_eq!(
            new_bundle(&text, test_support::regressor())
                .expect_err("the version should be rejected"),
            FormatError::FeatureVersion { found: 3 }
        );
        for bundle in [bundle(), station_term_bundle(STATION_TERMS)] {
            let site_input = bundle.site_input();
            let bytes = bundle.to_bytes();
            assert_eq!(
                read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
                FormatError::FeatureVersion { found: 3 },
                "{site_input:?}"
            );
        }
    }

    #[test]
    fn rejects_other_feature_names() {
        let bytes = bundle().to_bytes();
        for (name, other) in [("=mj ", "=mw "), (" log_arv ", " station_term ")] {
            let text = CANONICAL.replace(name, other);
            assert_ne!(text, CANONICAL, "{other}");

            assert_eq!(
                new_bundle(&text, test_support::regressor())
                    .expect_err("the names should be rejected"),
                FormatError::FeatureNames,
                "{other}"
            );
            assert_eq!(
                read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
                FormatError::FeatureNames,
                "{other}"
            );
        }
        let bytes = station_term_bundle(STATION_TERMS).to_bytes();
        let text = STATION_TERM_CANONICAL.replace(" station_term ", " log_arv ");
        assert_eq!(
            read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
            FormatError::FeatureNames,
            "log_arv in version 2"
        );
    }

    #[test]
    fn rejects_models_that_take_another_site_input() {
        // A file holds the feature names of the manifest alone, so these models
        // would be read back as taking the manifest's site input.
        let wrong_features = FormatError::Model(ModelError::WrongFeatures { index: 10 });
        let (classifier, regressor) = (test_support::classifier, test_support::regressor);
        let station_term_models = ModelBundle::new(
            manifest(CANONICAL),
            taking_station_term(classifier()),
            taking_station_term(regressor()),
            slabs(),
            None,
        );
        assert_eq!(
            station_term_models.expect_err("the models should be rejected"),
            wrong_features
        );
        let arv_models = ModelBundle::new(
            manifest(STATION_TERM_CANONICAL),
            classifier(),
            regressor(),
            slabs(),
            Some(station_terms(STATION_TERMS)),
        );
        assert_eq!(
            arv_models.expect_err("the models should be rejected"),
            wrong_features
        );
        let one_arv_model = ModelBundle::new(
            manifest(STATION_TERM_CANONICAL),
            taking_station_term(classifier()),
            regressor(),
            slabs(),
            Some(station_terms(STATION_TERMS)),
        );
        assert_eq!(
            one_arv_model.expect_err("the regressor should be rejected"),
            wrong_features
        );
    }

    #[test]
    fn checks_the_classifier_before_the_regressor() {
        let bundle = ModelBundle::new(
            manifest(CANONICAL),
            taking_station_term(test_support::classifier()),
            test_support::classifier(),
            slabs(),
            None,
        );
        assert_eq!(
            bundle.expect_err("the models should be rejected"),
            FormatError::Model(ModelError::WrongFeatures { index: 10 }),
            "the regressor has the wrong objective"
        );
    }

    #[test]
    fn checks_the_models_before_the_hurdle_values() {
        let text = CANONICAL.replace(
            "hurdle_felt_probability=0.35",
            "hurdle_felt_probability=1.5",
        );
        let bundle = ModelBundle::new(
            manifest(&text),
            test_support::classifier(),
            taking_station_term(test_support::regressor()),
            slabs(),
            None,
        );
        assert_eq!(
            bundle.expect_err("the regressor should be rejected"),
            FormatError::Model(ModelError::WrongFeatures { index: 10 })
        );
    }

    #[test]
    fn rejects_invalid_hurdle_values() {
        let text = CANONICAL.replace(
            "hurdle_felt_probability=0.35",
            "hurdle_felt_probability=1.5",
        );
        assert_eq!(
            new_bundle(&text, test_support::regressor())
                .expect_err("the hurdle should be rejected"),
            FormatError::Model(ModelError::InvalidHurdleParams)
        );
    }

    #[test]
    fn new_rejects_a_manifest_too_large_to_read_back() {
        let text = format!("{CANONICAL}source={}\n", "a".repeat(MAX_MANIFEST_BYTES));
        assert_eq!(
            new_bundle(&text, test_support::regressor())
                .expect_err("the manifest should be rejected"),
            FormatError::LimitExceeded {
                what: "bytes in the manifest"
            }
        );
    }

    #[test]
    fn new_rejects_a_tree_too_large_to_read_back() {
        let limit = FormatError::LimitExceeded {
            what: "leaves in a tree",
        };
        let leaves = forest_section::MAX_LEAVES + 1;
        let classifier = ModelBundle::new(
            manifest(CANONICAL),
            chain(leaves, Objective::Binary),
            test_support::regressor(),
            slabs(),
            None,
        );
        assert_eq!(
            classifier.expect_err("the classifier should be rejected"),
            limit
        );
        let regressor = new_bundle(CANONICAL, chain(leaves, Objective::Regression));
        assert_eq!(
            regressor.expect_err("the regressor should be rejected"),
            limit
        );
    }

    #[test]
    fn reads_back_a_tree_at_the_limit() {
        let bundle = new_bundle(
            CANONICAL,
            chain(forest_section::MAX_LEAVES, Objective::Regression),
        )
        .expect("the bundle should be valid");
        ModelBundle::from_bytes(&bundle.to_bytes()).expect("the file should be read back");
    }

    #[test]
    fn new_rejects_a_forest_too_large_to_read_back() {
        // Compared with `err()`, so that a failure does not print every tree.
        let limit = Some(FormatError::LimitExceeded {
            what: "trees in a forest",
        });
        let trees = forest_section::MAX_TREES + 1;
        let classifier = ModelBundle::new(
            manifest(CANONICAL),
            one_leaf_trees(trees, Objective::Binary),
            test_support::regressor(),
            slabs(),
            None,
        );
        assert_eq!(classifier.err(), limit, "the classifier");
        let regressor = new_bundle(CANONICAL, one_leaf_trees(trees, Objective::Regression));
        assert_eq!(regressor.err(), limit, "the regressor");
    }

    #[test]
    fn reads_back_a_forest_at_the_limit() {
        let bundle = new_bundle(
            CANONICAL,
            one_leaf_trees(forest_section::MAX_TREES, Objective::Regression),
        )
        .expect("the bundle should be valid");
        ModelBundle::from_bytes(&bundle.to_bytes()).expect("the file should be read back");
    }

    #[test]
    fn reads_back_a_manifest_at_the_limit() {
        let padding = MAX_MANIFEST_BYTES - CANONICAL.len() - "source=\n".len();
        let text = format!("{CANONICAL}source={}\n", "a".repeat(padding));
        let bundle =
            new_bundle(&text, test_support::regressor()).expect("the bundle should be valid");
        assert_eq!(bundle.manifest().to_string().len(), MAX_MANIFEST_BYTES);
        ModelBundle::from_bytes(&bundle.to_bytes()).expect("the file should be read back");
    }

    #[test]
    fn rejects_bytes_left_in_a_section() {
        let bytes = bundle().to_bytes();
        let classifier = [&bytes[section_range(&bytes, *b"CLSF")], &[0]].concat();
        assert_eq!(
            read_error(&with_section(&bytes, *b"CLSF", &classifier)),
            FormatError::TrailingBytes
        );
    }

    #[test]
    fn rejects_a_section_cut_short() {
        let bytes = bundle().to_bytes();
        let kuril = section_range(&bytes, *b"SLBK");
        let cut = &bytes[kuril.start..kuril.end - 1];
        assert_eq!(
            read_error(&with_section(&bytes, *b"SLBK", cut)),
            FormatError::Truncated
        );
    }

    #[test]
    fn rejects_swapped_models() {
        let bytes = bundle().to_bytes();
        let classifier = bytes[section_range(&bytes, *b"CLSF")].to_vec();
        let regressor = bytes[section_range(&bytes, *b"RGSR")].to_vec();
        let swapped = with_section(&bytes, *b"CLSF", &regressor);
        let swapped = with_section(&swapped, *b"RGSR", &classifier);
        assert_eq!(
            read_error(&swapped),
            FormatError::Model(ModelError::WrongObjective {
                expected: Objective::Binary,
                found: Objective::Regression,
            })
        );
    }

    #[test]
    fn checks_the_manifest_before_reading_the_models() {
        // A file for features of another version, whose classifier this
        // library cannot read either.
        let bytes = bundle().to_bytes();
        let text = CANONICAL.replace("feature_version=1", "feature_version=3");
        let other_version = with_section(&bytes, *b"MNFT", text.as_bytes());
        let unreadable = with_section(&other_version, *b"CLSF", &[0xFF]);
        assert_eq!(
            read_error(&unreadable),
            FormatError::FeatureVersion { found: 3 }
        );
    }

    #[test]
    fn names_the_feature_version_of_a_manifest_it_cannot_parse() {
        // Features of another version may come with a key this library does
        // not know.
        let bytes = bundle().to_bytes();
        let text = format!(
            "{}feature_params=a\n",
            CANONICAL.replace("feature_version=1", "feature_version=3")
        );
        assert_eq!(
            read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
            FormatError::FeatureVersion { found: 3 }
        );
    }

    #[test]
    fn names_the_feature_version_of_a_manifest_missing_a_key() {
        let bytes = bundle().to_bytes();
        let text = CANONICAL
            .replace("model_id=synthetic-2026-10\n", "")
            .replace("feature_version=1", "feature_version=3");
        assert_eq!(
            Manifest::parse(&text),
            Err(ManifestError::MissingKey { key: "model_id" })
        );
        assert_eq!(
            read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
            FormatError::FeatureVersion { found: 3 }
        );
    }

    #[test]
    fn reports_the_manifest_error_when_the_feature_version_is_supported() {
        let bytes = bundle().to_bytes();
        let text = format!("{CANONICAL}feature_params=a\n");
        assert_eq!(
            read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
            FormatError::Manifest(ManifestError::UnknownKey {
                line: CANONICAL.lines().count() + 1
            })
        );
    }

    #[test]
    fn a_station_term_source_belongs_to_feature_version_2() {
        let bytes = bundle().to_bytes();
        let arv = STATION_TERM_CANONICAL.replace("feature_version=2", "feature_version=1");
        let unknown = STATION_TERM_CANONICAL.replace("feature_version=2", "feature_version=3");
        let missing = STATION_TERM_CANONICAL.replace("station_term_source=", "source=");
        let cases = [
            (
                arv,
                FormatError::Manifest(ManifestError::UnknownKey { line: 9 }),
            ),
            (unknown, FormatError::FeatureVersion { found: 3 }),
            (
                missing,
                FormatError::Manifest(ManifestError::MissingKey {
                    key: "station_term_source",
                }),
            ),
        ];
        for (text, error) in cases {
            assert_eq!(
                read_error(&with_section(&bytes, *b"MNFT", text.as_bytes())),
                error
            );
        }
    }

    #[test]
    fn version_errors_name_the_versions_that_are_read() {
        for error in [
            FormatError::UnsupportedVersion { found: 3 },
            FormatError::FeatureVersion { found: 3 },
        ] {
            let text = error.to_string();
            assert!(text.ends_with("version 3, not 1 or 2"), "{text}");
        }
    }

    #[test]
    fn bundle_is_send_and_sync() {
        fn assert_send_and_sync<T: Send + Sync>() {}
        assert_send_and_sync::<ModelBundle>();
    }

    #[test]
    fn manifest_errors_are_the_source() {
        let error = FormatError::Manifest(ManifestError::MissingKey { key: "model_id" });
        let source = error
            .source()
            .expect("a manifest error should be the source");
        assert_eq!(
            source.to_string(),
            ManifestError::MissingKey { key: "model_id" }.to_string()
        );
    }

    #[test]
    fn model_errors_are_the_source() {
        let error = FormatError::Model(ModelError::NoLeaves);
        let source = error.source().expect("a model error should be the source");
        assert_eq!(source.to_string(), ModelError::NoLeaves.to_string());
        assert!(FormatError::Truncated.source().is_none(), "Truncated");
    }

    #[test]
    fn is_exported_at_the_crate_root() {
        let error: crate::FormatError = FormatError::Truncated;
        assert_eq!(error, FormatError::Truncated);
    }

    /// A reader that fails with `kind` on its first `failures` reads, then
    /// reads `bytes`.
    struct FailingReader {
        kind: io::ErrorKind,
        failures: usize,
        bytes: io::Cursor<Vec<u8>>,
    }

    impl FailingReader {
        fn new(kind: io::ErrorKind, failures: usize, bytes: Vec<u8>) -> Self {
            Self {
                kind,
                failures,
                bytes: io::Cursor::new(bytes),
            }
        }
    }

    impl io::Read for FailingReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if self.failures > 0 {
                self.failures -= 1;
                return Err(io::Error::from(self.kind));
            }
            self.bytes.read(buffer)
        }
    }

    /// A reader of `bytes` that panics when asked to read past them, so that
    /// reading on fails a test at once instead of running out of memory.
    struct StrictReader {
        bytes: io::Cursor<Vec<u8>>,
    }

    impl StrictReader {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                bytes: io::Cursor::new(bytes),
            }
        }
    }

    impl io::Read for StrictReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let count = self.bytes.read(buffer)?;
            assert!(
                count > 0 || buffer.is_empty(),
                "read past the end of the {} bytes",
                self.bytes.get_ref().len()
            );
            Ok(count)
        }
    }

    fn read_failure(reader: impl io::Read) -> ReadError {
        ModelBundle::read(reader).expect_err("reading should fail")
    }

    #[test]
    fn read_gives_what_from_bytes_gives() {
        let bytes = bundle().to_bytes();

        let read = ModelBundle::read(bytes.as_slice()).expect("the bytes should be a model file");

        assert_eq!(read.to_bytes(), bytes);
    }

    #[test]
    fn read_stops_after_a_wrong_magic() {
        let mut almost_the_magic = MAGIC;
        almost_the_magic[MAGIC.len() - 1] ^= 1;

        for bytes in [[0; MAGIC.len()], almost_the_magic] {
            let error = read_failure(StrictReader::new(bytes.to_vec()));

            assert!(
                matches!(error, ReadError::Format(FormatError::NotAModelFile)),
                "{bytes:?}: {error:?}"
            );
        }
    }

    #[test]
    fn read_rejects_a_reader_shorter_than_the_magic() {
        for bytes in [&b""[..], &MAGIC[..3]] {
            let error = read_failure(bytes);

            assert!(
                matches!(error, ReadError::Format(FormatError::NotAModelFile)),
                "{bytes:?}: {error:?}"
            );
        }
    }

    #[test]
    fn read_reports_bytes_after_the_magic_as_format_errors() {
        let mut bytes = MAGIC.to_vec();
        bytes.push(b'x');

        let error = read_failure(bytes.as_slice());

        assert!(
            matches!(error, ReadError::Format(FormatError::Truncated)),
            "{error:?}"
        );
    }

    #[test]
    fn read_reports_failed_reads_as_io_errors() {
        use std::io::Read;

        let first = read_failure(FailingReader::new(io::ErrorKind::Other, 1, MAGIC.to_vec()));
        let after_the_magic = read_failure(MAGIC.as_slice().chain(FailingReader::new(
            io::ErrorKind::Other,
            1,
            Vec::new(),
        )));

        for error in [first, after_the_magic] {
            assert!(
                matches!(&error, ReadError::Io(inner) if inner.kind() == io::ErrorKind::Other),
                "{error:?}"
            );
        }
    }

    #[test]
    fn read_retries_interrupted_reads() {
        let bytes = bundle().to_bytes();

        let read = ModelBundle::read(FailingReader::new(
            io::ErrorKind::Interrupted,
            1,
            bytes.clone(),
        ))
        .expect("an interrupted read should be retried");

        assert_eq!(read.to_bytes(), bytes);
    }

    #[test]
    fn read_errors_are_transparent() {
        let format = ReadError::Format(FormatError::NotAModelFile);
        let failed_read = ReadError::Io(io::Error::other("disk on fire"));

        assert_eq!(format.to_string(), FormatError::NotAModelFile.to_string());
        assert!(format.source().is_none(), "{:?}", format.source());
        assert_eq!(
            ReadError::Format(FormatError::Manifest(ManifestError::MissingKey {
                key: "model_id"
            }))
            .source()
            .map(ToString::to_string),
            Some(ManifestError::MissingKey { key: "model_id" }.to_string())
        );
        assert_eq!(failed_read.to_string(), "disk on fire");
        assert!(failed_read.source().is_none(), "{:?}", failed_read.source());
        // An I/O error that wraps another error has that error's source.
        assert_eq!(
            ReadError::Io(io::Error::other(FormatError::Manifest(
                ManifestError::MissingKey { key: "model_id" }
            )))
            .source()
            .map(ToString::to_string),
            Some(ManifestError::MissingKey { key: "model_id" }.to_string())
        );
    }
}
