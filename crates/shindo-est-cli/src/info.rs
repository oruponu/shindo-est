//! The `info` command: prints the manifest of a model file and the number of
//! its station terms.

use std::error::Error;
use std::fs::File;
use std::path::Path;

use shindo_est::ModelBundle;

use crate::report::FileError;

/// Reads the model file at `model` and returns its manifest in canonical form.
/// If the file has a table of station terms, a line with the number of its rows
/// follows.
pub(crate) fn run(model: &Path) -> Result<String, Box<dyn Error>> {
    use std::fmt::Write;

    let bundle = load(model)?;
    let mut text = bundle.manifest().to_string();
    if let Some(terms) = bundle.station_terms() {
        writeln!(text, "station_term_count={}", terms.len())?;
    }
    Ok(text)
}

/// Reads the model file at `model`, naming the file in an error. Stops at the
/// first bytes of a file that does not start like a model file.
pub(crate) fn load(model: &Path) -> Result<ModelBundle, FileError> {
    let file = File::open(model).map_err(|error| FileError::new(model, error.into()))?;
    ModelBundle::read(file).map_err(|error| FileError::new(model, error.into()))
}
