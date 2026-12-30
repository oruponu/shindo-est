//! Runs the `shindo-est` binary on the model file fixtures.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Output};

use shindo_est::{FormatError, ModelBundle, ModelError, lightgbm_text};

/// The text files that `pack` takes for a model file, in `tests/fixtures`.
struct Inputs {
    station_terms: Option<&'static str>,
    paths: [&'static str; 5],
}

/// The inputs of the fixture whose models take the ARV.
const ARV: Inputs = Inputs {
    station_terms: None,
    paths: [
        "bundle/manifest.txt",
        "bundle/classifier.txt",
        "bundle/regressor.txt",
        "bundle/kuril.csv",
        "bundle/izu_bonin.csv",
    ],
};

/// The inputs of the fixture whose models take the station term.
const STATION_TERM: Inputs = Inputs {
    station_terms: Some("station-term-bundle/station_terms.csv"),
    paths: [
        "station-term-bundle/manifest.txt",
        "station-term-bundle/classifier.txt",
        "station-term-bundle/regressor.txt",
        "bundle/kuril.csv",
        "bundle/izu_bonin.csv",
    ],
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn run(arguments: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_shindo-est"))
        .args(arguments)
        .output()
        .expect("the binary should run")
}

/// Runs the binary as [`run`] does, but kills it and fails the test if it has
/// not exited within 10 seconds, so that a binary that reads without end
/// fails at once instead of running out of memory.
#[cfg(unix)]
fn run_with_deadline(arguments: &[&Path]) -> Output {
    use std::process::Stdio;
    use std::thread;
    use std::time::{Duration, Instant};

    const DEADLINE: Duration = Duration::from_secs(10);
    const POLL_INTERVAL: Duration = Duration::from_millis(10);

    let mut child = Command::new(env!("CARGO_BIN_EXE_shindo-est"))
        .args(arguments)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary should start");
    let started = Instant::now();
    loop {
        let status = child.try_wait().expect("the binary can be waited for");
        if status.is_some() {
            break;
        }
        if started.elapsed() > DEADLINE {
            child.kill().expect("the binary can be killed");
            child.wait().expect("the killed binary can be waited for");
            panic!("the binary did not exit within {DEADLINE:?}");
        }
        thread::sleep(POLL_INTERVAL);
    }
    child
        .wait_with_output()
        .expect("the output of the binary can be read")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("the output is UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("the errors are UTF-8")
}

/// A folder of its own for one test, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(test: &str) -> Self {
        let path = env::temp_dir().join(format!("shindo-est-cli-{}-{test}", process::id()));
        // A run that was stopped may have left a folder of the same name, as
        // process IDs are reused, so the test starts from an empty one.
        let _ = fs::remove_dir_all(&path);
        fs::create_dir(&path).expect("the temporary folder should be creatable");
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Returns the names of the files in the folder, sorted.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .expect("the temporary folder is readable")
            .map(|entry| {
                let entry = entry.expect("the temporary folder is readable");
                entry.file_name().to_string_lossy().into_owned()
            })
            .collect();
        names.sort();
        names
    }

    /// Copies the file `name` of `tests/fixtures` into the folder, with `old`
    /// replaced by `new`, and returns the copy's path.
    fn copy_with(&self, name: &str, old: &str, new: &str) -> PathBuf {
        let source = fixture(name);
        let text = fs::read_to_string(&source).expect("the fixture is readable");
        assert!(text.contains(old), "{name} has no {old:?}");
        let file_name = source.file_name().expect("the name is that of a file");
        let path = self.0.join(file_name);
        fs::write(&path, text.replace(old, new)).expect("the copy should be writable");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // A folder left behind is only clutter in the temporary folder.
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Runs `pack` on `inputs`, with `replaced` in place of the input of the same
/// file name, into `out`.
fn pack(inputs: &Inputs, replaced: Option<&Path>, out: &Path) -> Output {
    let resolve = |name| {
        let path = fixture(name);
        match replaced {
            Some(replaced) if replaced.file_name() == path.file_name() => replaced.to_path_buf(),
            _ => path,
        }
    };
    let mut arguments = vec![PathBuf::from("pack")];
    if let Some(name) = inputs.station_terms {
        arguments.push(PathBuf::from("--station-terms"));
        arguments.push(resolve(name));
    }
    arguments.extend(inputs.paths.map(resolve));
    arguments.push(out.to_path_buf());
    let arguments: Vec<&Path> = arguments.iter().map(PathBuf::as_path).collect();
    run(&arguments)
}

/// Asserts that the file at `path` holds `expected`, naming the first byte
/// that differs, as printing whole model files would bury it.
fn assert_same_bytes(path: &Path, expected: &[u8]) {
    let written = fs::read(path).expect("pack writes the model file");
    let first_difference = written
        .iter()
        .zip(expected)
        .position(|(written_byte, expected_byte)| written_byte != expected_byte);
    assert!(
        written == expected,
        "{} has {} bytes, expected {}; the first differing byte is at {:?}",
        path.display(),
        written.len(),
        expected.len(),
        first_difference
    );
}

#[test]
fn pack_rebuilds_the_fixture() {
    let dir = TempDir::new("pack_rebuilds_the_fixture");
    let out = dir.path("model.bin");

    let output = pack(&ARV, None, &out);

    assert!(output.status.success(), "{}", stderr(&output));
    let expected = fs::read(fixture("bundle/model.bin")).expect("the fixture is readable");
    assert_same_bytes(&out, &expected);
    assert_eq!(
        stdout(&output),
        format!(
            "wrote {}: {} bytes, model synthetic-fixture\n",
            out.display(),
            expected.len()
        )
    );
    assert_eq!(dir.names(), ["model.bin"]);
}

#[test]
fn pack_rebuilds_the_station_term_fixture() {
    let dir = TempDir::new("pack_rebuilds_the_station_term_fixture");
    let out = dir.path("model.bin");

    let output = pack(&STATION_TERM, None, &out);

    assert!(output.status.success(), "{}", stderr(&output));
    let expected =
        fs::read(fixture("station-term-bundle/model.bin")).expect("the fixture is readable");
    assert_same_bytes(&out, &expected);
    assert_eq!(dir.names(), ["model.bin"]);
}

#[test]
fn pack_needs_station_terms_only_for_models_that_take_them() {
    let dir = TempDir::new("pack_needs_station_terms_only_for_models_that_take_them");
    let missing = Inputs {
        station_terms: None,
        ..STATION_TERM
    };
    let extra = Inputs {
        station_terms: STATION_TERM.station_terms,
        ..ARV
    };
    for (case, inputs) in [("missing", missing), ("extra", extra)] {
        let output = pack(&inputs, None, &dir.path("model.bin"));

        let errors = stderr(&output);
        assert_eq!(output.status.code(), Some(1), "{case}: {errors}");
        let mismatch = FormatError::StationTermsMismatch.to_string();
        assert!(errors.contains(&mismatch), "{case}: {errors}");
        assert!(dir.names().is_empty(), "{case}: {:?}", dir.names());
    }
}

#[test]
fn pack_keeps_a_station_term_in_exponent_notation() {
    let dir = TempDir::new("pack_keeps_a_station_term_in_exponent_notation");
    let table = dir.path("station_terms.csv");
    fs::write(
        &table,
        "number,station_term\n9990001,3.2e-05\n9990002,-1.7e-06\n",
    )
    .expect("the table should be writable");
    let out = dir.path("model.bin");

    let output = pack(&STATION_TERM, Some(&table), &out);

    assert!(output.status.success(), "{}", stderr(&output));
    let bytes = fs::read(&out).expect("pack writes the model file");
    let bundle = ModelBundle::from_bytes(&bytes).expect("pack writes a model file");
    for (number, term) in [("9990001", 3.2e-5_f64), ("9990002", -1.7e-6_f64)] {
        let found = bundle.station_term(number);
        assert_eq!(found.to_bits(), term.to_bits(), "{number}: {found:e}");
    }
}

#[test]
fn pack_names_the_line_of_a_broken_station_term() {
    let dir = TempDir::new("pack_names_the_line_of_a_broken_station_term");
    let table = dir.copy_with(
        "station-term-bundle/station_terms.csv",
        "9990001,0.4",
        "9990001,x",
    );

    let output = pack(&STATION_TERM, Some(&table), &dir.path("model.bin"));

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let errors = stderr(&output);
    let start = format!("shindo-est: {}: line 4: ", table.display());
    assert!(errors.starts_with(&start), "{errors}");
    assert_eq!(dir.names(), ["station_terms.csv"]);
}

#[test]
fn pack_replaces_an_existing_file() {
    let dir = TempDir::new("pack_replaces_an_existing_file");
    let out = dir.path("model.bin");
    fs::write(&out, "old").expect("the file should be writable");

    let output = pack(&ARV, None, &out);

    assert!(output.status.success(), "{}", stderr(&output));
    let expected = fs::read(fixture("bundle/model.bin")).expect("the fixture is readable");
    assert_same_bytes(&out, &expected);
    assert_eq!(dir.names(), ["model.bin"]);
}

#[test]
fn pack_keeps_an_existing_file_when_it_fails() {
    let dir = TempDir::new("pack_keeps_an_existing_file_when_it_fails");
    let manifest = dir.copy_with(
        "bundle/manifest.txt",
        "hurdle_felt_probability=0.35",
        "hurdle_felt_probability=1.5",
    );
    let out = dir.path("model.bin");
    fs::write(&out, "old").expect("the file should be writable");

    let output = pack(&ARV, Some(&manifest), &out);

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert_eq!(fs::read(&out).expect("the file is readable"), b"old");
    assert_eq!(dir.names(), ["manifest.txt", "model.bin"]);
}

#[test]
fn pack_removes_its_new_file_when_it_cannot_replace_the_output() {
    let dir = TempDir::new("pack_removes_its_new_file_when_it_cannot_replace_the_output");
    // A file cannot be moved over a folder.
    let out = dir.path("model.bin");
    fs::create_dir(&out).expect("the folder should be creatable");

    let output = pack(&ARV, None, &out);

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let errors = stderr(&output);
    assert!(errors.contains(&out.display().to_string()), "{errors}");
    assert!(out.is_dir(), "pack removed the folder {}", out.display());
    assert_eq!(dir.names(), ["model.bin"]);
}

#[test]
fn pack_reports_the_cause_and_writes_nothing() {
    let dir = TempDir::new("pack_reports_the_cause_and_writes_nothing");
    let manifest = dir.copy_with(
        "bundle/manifest.txt",
        "hurdle_felt_probability=0.35",
        "hurdle_felt_probability=1.5",
    );
    let out = dir.path("model.bin");

    let output = pack(&ARV, Some(&manifest), &out);

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(!out.exists(), "pack wrote {}", out.display());
    let errors = stderr(&output);
    assert!(errors.starts_with("shindo-est: "), "{errors}");
    let format_error = FormatError::Model(ModelError::InvalidHurdleParams).to_string();
    let model_error = ModelError::InvalidHurdleParams.to_string();
    assert!(errors.contains(&format_error), "{errors}");
    assert!(errors.contains(&model_error), "{errors}");
}

#[test]
fn pack_names_the_file_it_cannot_parse() {
    let dir = TempDir::new("pack_names_the_file_it_cannot_parse");
    let classifier = dir.path("classifier.txt");
    fs::write(&classifier, "tree\n").expect("the copy should be writable");
    let error = lightgbm_text::parse("tree\n").expect_err("the text is not a model");

    let output = pack(&ARV, Some(&classifier), &dir.path("model.bin"));

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let errors = stderr(&output);
    assert!(
        errors.contains(&classifier.display().to_string()),
        "{errors}"
    );
    assert!(errors.contains(&error.to_string()), "{errors}");
}

#[test]
fn info_prints_the_manifest() {
    let output = run(&[Path::new("info"), &fixture("bundle/model.bin")]);

    assert!(output.status.success(), "{}", stderr(&output));
    let manifest =
        fs::read_to_string(fixture("bundle/manifest.txt")).expect("the fixture is readable");
    assert_eq!(stdout(&output), manifest);
}

#[test]
fn info_counts_the_station_terms_after_the_manifest() {
    let output = run(&[Path::new("info"), &fixture("station-term-bundle/model.bin")]);

    assert!(output.status.success(), "{}", stderr(&output));
    let manifest = fs::read_to_string(fixture("station-term-bundle/manifest.txt"))
        .expect("the fixture is readable");
    assert_eq!(stdout(&output), format!("{manifest}station_term_count=4\n"));
}

#[test]
fn info_reports_a_file_that_is_not_a_model() {
    let manifest = fixture("bundle/manifest.txt");

    let output = run(&[Path::new("info"), &manifest]);

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let errors = stderr(&output);
    assert!(errors.contains(&manifest.display().to_string()), "{errors}");
    assert!(errors.contains("not a model file"), "{errors}");
}

#[test]
fn info_names_a_file_it_cannot_read() {
    let dir = TempDir::new("info_names_a_file_it_cannot_read");
    let missing = dir.path("missing.bin");

    let output = run(&[Path::new("info"), &missing]);

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let errors = stderr(&output);
    assert!(errors.contains(&missing.display().to_string()), "{errors}");
}

#[cfg(unix)]
#[test]
fn info_stops_at_the_magic_of_an_endless_file() {
    let output = run_with_deadline(&[Path::new("info"), Path::new("/dev/zero")]);

    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    let errors = stderr(&output);
    assert!(errors.contains("/dev/zero"), "{errors}");
    assert!(errors.contains("not a model file"), "{errors}");
}

#[test]
fn prints_the_usage_on_request() {
    let output = run(&[Path::new("--help")]);

    assert!(output.status.success(), "{}", stderr(&output));
    let usage = stdout(&output);
    assert!(usage.starts_with("usage:"), "{usage}");
    assert_eq!(stderr(&output), "");
}

#[test]
fn usage_errors_exit_with_2() {
    let output = run(&[]);

    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    let errors = stderr(&output);
    assert!(errors.contains("usage:"), "{errors}");
}

#[test]
fn misplaced_station_terms_exit_with_2() {
    for words in [
        &["pack", "--station-terms"][..],
        &["pack", "m", "c", "r", "k", "--station-terms", "t"],
    ] {
        let arguments: Vec<&Path> = words.iter().map(Path::new).collect();

        let output = run(&arguments);

        let errors = stderr(&output);
        assert_eq!(output.status.code(), Some(2), "{words:?}: {errors}");
        assert!(
            errors.starts_with("shindo-est: --station-terms "),
            "{words:?}: the first line should name the option, as the usage names it in any \
             case: {errors}"
        );
        assert!(errors.contains("usage:"), "{words:?}: {errors}");
    }
}

#[test]
fn prints_the_version() {
    let output = run(&[Path::new("--version")]);

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        stdout(&output),
        format!("shindo-est {}\n", env!("CARGO_PKG_VERSION"))
    );
}
