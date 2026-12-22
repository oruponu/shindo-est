//! Model handles: opening a model file, the strings and the station terms of a
//! model, and closing it.

use std::ffi::{CStr, CString, c_char};
use std::fs::File;
use std::ptr;

use shindo_est::ModelBundle;

use crate::{
    SHINDO_EST_ERROR_INVALID_MODEL_FILE, SHINDO_EST_ERROR_INVALID_PATH,
    SHINDO_EST_ERROR_INVALID_STATION_NUMBER, SHINDO_EST_ERROR_IO, SHINDO_EST_ERROR_PANIC,
    SHINDO_EST_OK, codes, guard, pointer,
};

/// An open model. C callers see only pointers to it, which
/// `shindo_est_model_open` and `shindo_est_model_open_file` return and
/// `shindo_est_model_close` frees.
#[expect(non_camel_case_types, reason = "the name is the C name")]
pub struct shindo_est_model {
    bundle: ModelBundle,
    model_id: CString,
    manifest: CString,
}

impl shindo_est_model {
    /// Wraps a bundle with the strings the C ABI returns for it.
    fn new(bundle: ModelBundle) -> Result<Self, i32> {
        let manifest = bundle.manifest();
        // The manifest rules leave no NUL in either string, so this error
        // only guards against a broken rule.
        let model_id =
            CString::new(manifest.model_id()).map_err(|_| SHINDO_EST_ERROR_INVALID_MODEL_FILE)?;
        let manifest =
            CString::new(manifest.to_string()).map_err(|_| SHINDO_EST_ERROR_INVALID_MODEL_FILE)?;
        Ok(Self {
            bundle,
            model_id,
            manifest,
        })
    }

    /// Returns the model file the handle holds.
    #[must_use]
    pub(crate) fn bundle(&self) -> &ModelBundle {
        &self.bundle
    }
}

/// Opens a model from the bytes of a model file.
fn open(bytes: &[u8]) -> Result<Box<shindo_est_model>, i32> {
    let bundle =
        ModelBundle::from_bytes(bytes).map_err(|error| codes::from_format_error(&error))?;
    shindo_est_model::new(bundle).map(Box::new)
}

/// Opens the model file at a UTF-8 path. [`ModelBundle::read`] checks the
/// magic before reading the rest, so that a large file of another kind is
/// not read whole.
fn open_file(utf8_path: &CStr) -> Result<Box<shindo_est_model>, i32> {
    let path = utf8_path
        .to_str()
        .map_err(|_| SHINDO_EST_ERROR_INVALID_PATH)?;
    let file = File::open(path).map_err(|_| SHINDO_EST_ERROR_IO)?;
    let bundle = ModelBundle::read(file).map_err(|error| codes::from_read_error(&error))?;
    shindo_est_model::new(bundle).map(Box::new)
}

/// Returns the station term of the station with a UTF-8 number, or 0 when the
/// bundle has no table or its table does not have the number.
fn station_term(bundle: &ModelBundle, utf8_number: &CStr) -> Result<f64, i32> {
    let number = utf8_number
        .to_str()
        .map_err(|_| SHINDO_EST_ERROR_INVALID_STATION_NUMBER)?;
    Ok(bundle.station_term(number))
}

/// Checks `out`, writes `on_error` there, runs `compute`, and writes the value
/// it returns over `on_error`. Returns the code of the first error, or
/// `SHINDO_EST_OK`.
///
/// # Safety
///
/// If `out` passes [`pointer::check`], it must stay valid for writing one `T`
/// until this returns, and `compute` must not access that memory.
#[must_use]
unsafe fn write_into<T>(out: *mut T, on_error: T, compute: impl FnOnce() -> Result<T, i32>) -> i32 {
    if let Err(code) = pointer::check(out.cast_const(), 1) {
        return code;
    }
    // SAFETY: non-null and aligned: checked by `pointer::check` above. Valid
    // for writing: the caller's promise. Writing `on_error` first leaves it
    // there on every error, a panic included.
    unsafe { out.write(on_error) };
    match compute() {
        Ok(value) => {
            // SAFETY: as for the write above; the caller also promises that
            // `out` is still valid after `compute`.
            unsafe { out.write(value) };
            SHINDO_EST_OK
        }
        Err(code) => code,
    }
}

/// Writes the handle that `open_model` opens to `out`, or NULL on an error, as
/// [`write_into`] does.
///
/// # Safety
///
/// If `out` passes [`pointer::check`], it must stay valid for writing one
/// pointer until this returns, and `open_model` must not access that memory.
#[must_use]
unsafe fn open_into(
    out: *mut *mut shindo_est_model,
    open_model: impl FnOnce() -> Result<Box<shindo_est_model>, i32>,
) -> i32 {
    let open_raw = || open_model().map(Box::into_raw);
    // SAFETY: if `out` passes the check, it stays valid for writing, and
    // `open_model` does not access it: the caller's promise.
    unsafe { write_into(out, ptr::null_mut(), open_raw) }
}

/// Opens a model from the `length` bytes of a model file at `bytes`. The
/// library keeps no pointer to the bytes after the call, so the caller may
/// free them. On success, writes the handle to `*out` and returns
/// `SHINDO_EST_OK`. On any other code, writes NULL to `*out`, unless `out`
/// itself is NULL or misaligned. NULL `bytes` with `length` 0 reads as no
/// bytes.
///
/// # Safety
///
/// The library checks NULL pointers and alignment and returns an error for
/// them. Beyond that:
///
/// - If `bytes` is not NULL and `length` is not 0, `bytes` must point to
///   `length` bytes within one allocation (such as one array), valid for
///   reading, which nothing writes during the call.
/// - If `out` is not NULL and is aligned for a pointer, it must be valid for
///   writing one pointer.
#[unsafe(no_mangle)]
#[must_use]
pub unsafe extern "C" fn shindo_est_model_open(
    bytes: *const u8,
    length: usize,
    out: *mut *mut shindo_est_model,
) -> i32 {
    guard::catch(SHINDO_EST_ERROR_PANIC, || {
        let open_bytes = || {
            // SAFETY: `length` bytes within one allocation, valid for reading
            // and not written during the call, if not NULL and `length` is not
            // 0: the caller's promise.
            let bytes = unsafe { pointer::slice(bytes, length) }?;
            open(bytes)
        };
        // SAFETY: if `out` passes the check, it is valid for writing during
        // the call and lies outside the bytes, which nothing writes during the
        // call: the caller's promise.
        unsafe { open_into(out, open_bytes) }
    })
}

/// Opens the model file at the NUL-terminated UTF-8 path `utf8_path`, after
/// checking that it starts like a model file. On success, writes the handle
/// to `*out` and returns `SHINDO_EST_OK`. On any other code, writes NULL to
/// `*out`, unless `out` itself is NULL or misaligned.
///
/// # Safety
///
/// The library checks NULL pointers and alignment and returns an error for
/// them. Beyond that:
///
/// - If `utf8_path` is not NULL, it must point to a NUL-terminated string
///   within one allocation (such as one array) and at most `PTRDIFF_MAX`
///   bytes with the NUL, which nothing writes during the call.
/// - If `out` is not NULL and is aligned for a pointer, it must be valid for
///   writing one pointer.
#[unsafe(no_mangle)]
#[must_use]
pub unsafe extern "C" fn shindo_est_model_open_file(
    utf8_path: *const c_char,
    out: *mut *mut shindo_est_model,
) -> i32 {
    guard::catch(SHINDO_EST_ERROR_PANIC, || {
        let open_path = || {
            // SAFETY: NUL-terminated within one allocation and `PTRDIFF_MAX`
            // (`isize::MAX`) bytes, valid for reading, and not written during
            // the call, if not NULL: the caller's promise.
            let path = unsafe { pointer::c_str(utf8_path) }?;
            open_file(path)
        };
        // SAFETY: if `out` passes the check, it is valid for writing during
        // the call and lies outside the path, which nothing writes during the
        // call: the caller's promise.
        unsafe { open_into(out, open_path) }
    })
}

/// Closes a model and frees it. NULL does nothing.
///
/// # Safety
///
/// `model` must be NULL or a handle that `shindo_est_model_open` or
/// `shindo_est_model_open_file` returned and that is not closed yet. No other
/// thread may use the handle during or after the call, and the strings taken
/// from it become invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shindo_est_model_close(model: *mut shindo_est_model) {
    guard::catch((), || {
        if pointer::check(model.cast_const(), 1).is_err() {
            return;
        }
        // SAFETY: a handle from `Box::into_raw` in `open_into` that is not
        // closed yet and that nothing else uses: the caller's promise.
        drop(unsafe { Box::from_raw(model) });
    });
}

/// Returns the model ID of an open model, or NULL for NULL. The string
/// belongs to the handle and stays valid until the handle is closed.
///
/// # Safety
///
/// `model` must be NULL or an open handle.
#[unsafe(no_mangle)]
#[must_use]
pub unsafe extern "C" fn shindo_est_model_id(model: *const shindo_est_model) -> *const c_char {
    guard::catch(ptr::null(), || {
        // SAFETY: an open handle: the caller's promise.
        let model = unsafe { pointer::reference(model) };
        model.map_or(ptr::null(), |model| model.model_id.as_ptr())
    })
}

/// Returns the manifest of an open model, in its canonical text form, or NULL
/// for NULL. The string belongs to the handle and stays valid until the
/// handle is closed.
///
/// # Safety
///
/// `model` must be NULL or an open handle.
#[unsafe(no_mangle)]
#[must_use]
pub unsafe extern "C" fn shindo_est_model_manifest(
    model: *const shindo_est_model,
) -> *const c_char {
    guard::catch(ptr::null(), || {
        // SAFETY: an open handle: the caller's promise.
        let model = unsafe { pointer::reference(model) };
        model.map_or(ptr::null(), |model| model.manifest.as_ptr())
    })
}

/// Looks up the station term of the station with exactly the NUL-terminated
/// UTF-8 number `utf8_number`, to give as `station_term` of a site. Writes 0 to
/// `*out` for a number that is not in the model file's table, an empty one
/// included, and for every number if the file has no table.
///
/// The number ends at the first NUL. A caller that has a string with a length
/// must make sure itself that there is no NUL inside, or it gets the station
/// term of the part before the NUL.
///
/// Returns `SHINDO_EST_OK`, or the code of the first error found, checking in
/// this order: `out`, `model`, whether `utf8_number` is NULL, and then whether
/// it is valid UTF-8, which is checked for every model. On any error, writes
/// NaN to `*out`, unless `out` itself is NULL or misaligned.
///
/// Any number of threads may call this with the same model at once.
///
/// # Safety
///
/// The library checks NULL pointers and alignment and returns an error for
/// them. Beyond that:
///
/// - `model` must be NULL or an open handle, which no thread closes during
///   the call.
/// - If `utf8_number` is not NULL, it must point to a NUL-terminated string
///   within one allocation (such as one array) and at most `PTRDIFF_MAX`
///   bytes with the NUL, which nothing writes during the call.
/// - If `out` is not NULL and is aligned, it must be valid for writing one
///   double outside that string, which nothing else reads or writes during
///   the call.
#[unsafe(no_mangle)]
#[must_use]
pub unsafe extern "C" fn shindo_est_model_station_term(
    model: *const shindo_est_model,
    utf8_number: *const c_char,
    out: *mut f64,
) -> i32 {
    guard::catch(SHINDO_EST_ERROR_PANIC, || {
        let look_up = || {
            // SAFETY: an open handle that no thread closes during the call:
            // the caller's promise.
            let model = unsafe { pointer::reference(model) }?;
            // SAFETY: NUL-terminated within one allocation and `PTRDIFF_MAX`
            // (`isize::MAX`) bytes, valid for reading, and not written during
            // the call, if not NULL: the caller's promise.
            let number = unsafe { pointer::c_str(utf8_number) }?;
            station_term(&model.bundle, number)
        };
        // SAFETY: if `out` passes the check, it is valid for writing during
        // the call and lies outside the string, the only caller memory besides
        // the handle that `look_up` reads: the caller's promise.
        unsafe { write_into(out, f64::NAN, look_up) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_into_keeps_the_error_value_on_a_panic() {
        let mut out = 77.0;
        let code = guard::catch(SHINDO_EST_ERROR_PANIC, || {
            // SAFETY: `out` is valid for writing.
            unsafe {
                write_into(&raw mut out, f64::NAN, || {
                    panic!("a panic inside the library")
                })
            }
        });

        assert_eq!(code, SHINDO_EST_ERROR_PANIC);
        assert!(out.is_nan(), "{out}");
    }
}
