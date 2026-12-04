//! Sends every call in `expected.csv` to `shindo-est predict` as a JSON Lines
//! request and compares the answers with the file, bit for bit.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;

use serde_json::Value;

#[path = "../../../tests/rust/expected_csv.rs"]
mod expected_csv;

use expected_csv::{Call, Row};

/// The `class` of each intensity class from 0 to 9, as `docs/cli.md` writes
/// it.
const LABELS: [&str; 10] = ["0", "1", "2", "3", "4", "5-", "5+", "6-", "6+", "7"];

/// The `status` of each status code of `expected.csv`.
const STATUSES: [&str; 3] = ["ok", "out_of_scope", "invalid_input"];

/// The `intensity_class` of `expected.csv` for a site without an
/// instrumental intensity, whose `class` is null.
const NO_INTENSITY_CLASS: i32 = -1;

/// The keys every entry of `results` has, whatever its status.
const RESULT_KEYS: [&str; 5] = [
    "status",
    "class",
    "instrumental",
    "probability",
    "regression",
];

/// The calls of `expected.csv` with the answer to each.
struct Answered {
    calls: Vec<Call>,
    answers: Vec<Value>,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/bundle")
        .join(name)
}

/// Returns the JSON request line for `call` with the sites of `rows`.
fn request(id: usize, call: &Call, rows: &[&Row]) -> String {
    let mut sites = Vec::new();
    for row in rows {
        // A NaN becomes null, as the requests write unknown values.
        sites.push(serde_json::json!({
            "latitude": row.site_latitude,
            "longitude": row.site_longitude,
            "arv": row.site_arv,
        }));
    }
    let request = serde_json::json!({
        "id": id,
        "hypocenter": {
            "latitude": call.latitude,
            "longitude": call.longitude,
            "depth": call.depth,
            "magnitude": call.magnitude,
        },
        "sites": sites,
        "options": {"offset": call.offset},
    });
    request.to_string()
}

/// Runs `predict` on the fixture with `input` until the input ends.
fn run(input: String) -> Output {
    use std::io::Write;

    let mut child = Command::new(env!("CARGO_BIN_EXE_shindo-est"))
        .arg("predict")
        .arg("--model")
        .arg(fixture("model.bin"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary should start");
    let mut stdin = child.stdin.take().expect("stdin is piped");
    // The input is written on its own thread while this one reads the
    // answers, as the process stops reading when its full output pipe is
    // not read.
    let writer = thread::spawn(move || {
        stdin
            .write_all(input.as_bytes())
            .expect("the requests should be writable");
    });
    let output = child.wait_with_output().expect("the binary should finish");
    writer.join().expect("the requests are written");
    output
}

/// Sends every call of `expected.csv` in one run and reads the answers.
fn answered() -> Answered {
    let calls = expected_csv::parse(expected_csv::TEXT);
    let mut input = String::new();
    for (id, call) in calls.iter().enumerate() {
        input.push_str(&request(id, call, &expected_csv::rotated(&call.rows, id)));
        input.push('\n');
    }
    let output = run(input);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{errors}");
    let stdout = String::from_utf8(output.stdout).expect("the answers are UTF-8");
    let mut answers = Vec::new();
    for line in stdout.lines() {
        let answer: Value = serde_json::from_str(line).expect("each line is JSON");
        answers.push(answer);
    }
    assert_eq!(answers.len(), calls.len(), "{stdout}");
    Answered { calls, answers }
}

/// Like `object[key]`, but panics on a missing key instead of giving null.
fn field<'a>(object: &'a Value, key: &str) -> &'a Value {
    object
        .get(key)
        .unwrap_or_else(|| panic!("no {key} in {object}"))
}

/// Asserts that `value` is null for a NaN and otherwise the same number,
/// bit for bit.
fn assert_number(value: &Value, expected: f64, context: &str) {
    if expected.is_nan() {
        assert!(value.is_null(), "{context}: {value}");
    } else {
        let number = value
            .as_f64()
            .unwrap_or_else(|| panic!("{context}: {value} is not a number"));
        assert!(
            expected_csv::same_bits(number, expected),
            "{context}: {number} and {expected}"
        );
    }
}

/// Returns the `class` an intensity class of `expected.csv` is written as.
fn class(intensity_class: i32, context: &str) -> Value {
    if intensity_class == NO_INTENSITY_CLASS {
        return Value::Null;
    }
    let label = usize::try_from(intensity_class)
        .ok()
        .and_then(|index| LABELS.get(index))
        .unwrap_or_else(|| panic!("{context}: no intensity class {intensity_class}"));
    Value::from(*label)
}

#[test]
fn answers_match_expected_csv() {
    let Answered { calls, answers } = answered();

    let pairs = calls.iter().zip(&answers);
    for (id, (call, answer)) in pairs.enumerate() {
        assert_eq!(field(answer, "id"), &Value::from(id), "{answer}");
        assert_number(field(answer, "offset"), call.offset, &format!("call {id}"));
        let results = field(answer, "results")
            .as_array()
            .unwrap_or_else(|| panic!("results is not an array in {answer}"));
        let sent = expected_csv::rotated(&call.rows, id);
        assert_eq!(results.len(), sent.len(), "call {id}");
        let rows = results.iter().zip(sent);
        for (row_index, (result, row)) in rows.enumerate() {
            let context = format!("call {id}, row {row_index}");
            for key in RESULT_KEYS {
                field(result, key);
            }
            let status = usize::try_from(row.status).expect("statuses are 0 to 2");
            assert_eq!(field(result, "status"), STATUSES[status], "{context}");
            assert_eq!(
                field(result, "class"),
                &class(row.intensity_class, &context),
                "{context}"
            );
            assert_number(field(result, "instrumental"), row.instrumental, &context);
            assert_number(field(result, "probability"), row.probability, &context);
            assert_number(field(result, "regression"), row.regression, &context);
        }
    }
}

#[test]
fn expected_csv_has_rows_without_values() {
    let Answered { calls, answers } = answered();
    let mut rows_without_values = 0;

    let pairs = calls.iter().zip(&answers);
    for (id, (call, answer)) in pairs.enumerate() {
        let results = field(answer, "results")
            .as_array()
            .expect("results is an array");
        let rows = results.iter().zip(expected_csv::rotated(&call.rows, id));
        for (result, row) in rows {
            if row.instrumental.is_nan() {
                rows_without_values += 1;
                assert!(field(result, "instrumental").is_null(), "{result}");
                assert!(field(result, "class").is_null(), "{result}");
            }
        }
    }

    assert!(rows_without_values > 0, "{rows_without_values}");
}
