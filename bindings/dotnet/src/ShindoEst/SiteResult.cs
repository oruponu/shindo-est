// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>The prediction for one site.</summary>
/// <param name="Status">
/// Whether the site got an intensity. The values are NaN unless it is
/// <see cref="SiteStatus.Ok"/>.
/// </param>
/// <param name="IntensityClass">
/// JMA intensity class of <paramref name="Instrumental"/>, 0 to 9 as
/// <see cref="Intensity.ClassOf"/> returns it, or -1 when it is NaN.
/// </param>
/// <param name="Instrumental">
/// The instrumental intensity after the hurdle rule, with the offset.
/// </param>
/// <param name="Probability">
/// The probability that the site is felt, with the offset applied.
/// </param>
/// <param name="Regression">
/// The regressor's instrumental intensity before the offset, for diagnosis.
/// </param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct SiteResult(
    SiteStatus Status, int IntensityClass, double Instrumental, double Probability,
    double Regression);
