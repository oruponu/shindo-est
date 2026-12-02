//! Labels of the JMA intensity classes.

use shindo_est::IntensityClass;
use wasm_bindgen::prelude::wasm_bindgen;

/// The JMA intensity classes in the order of their numbers, 0 to 9.
const CLASSES: [IntensityClass; 10] = [
    IntensityClass::Zero,
    IntensityClass::One,
    IntensityClass::Two,
    IntensityClass::Three,
    IntensityClass::Four,
    IntensityClass::FiveLower,
    IntensityClass::FiveUpper,
    IntensityClass::SixLower,
    IntensityClass::SixUpper,
    IntensityClass::Seven,
];

/// The number of the highest class, 9, which is intensity 7.
const HIGHEST_CLASS: f64 = 9.0;

/// Returns the label of a JMA intensity class, such as "5-", or `undefined`
/// if `value` is not an integer from 0 to 9.
///
/// The value is taken as a JavaScript number, so that NaN, fractions, and
/// numbers out of range are not converted to a class on the way in.
#[wasm_bindgen(js_name = intensityLabel)]
#[must_use]
pub fn intensity_label(value: f64) -> Option<String> {
    // NaN and the infinities have a NaN fraction, and fail this check too.
    if value.fract() != 0.0 || !(0.0..=HIGHEST_CLASS).contains(&value) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is an integer from 0 to 9"
    )]
    let index = value as usize;
    CLASSES.get(index).map(|class| class.label().to_owned())
}

#[cfg(test)]
mod tests {
    #[test]
    fn intensity_label_names_each_class() {
        assert_eq!(super::intensity_label(0.0).as_deref(), Some("0"));
        assert_eq!(super::intensity_label(5.0).as_deref(), Some("5-"));
        assert_eq!(super::intensity_label(9.0).as_deref(), Some("7"));
    }

    #[test]
    fn intensity_label_rejects_values_that_are_not_classes() {
        for value in [
            f64::NAN,
            f64::INFINITY,
            -0.5,
            -1.0,
            5.5,
            10.0,
            4_294_967_296.0,
        ] {
            assert_eq!(super::intensity_label(value), None, "{value}");
        }
    }
}
