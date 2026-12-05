// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>An earthquake source.</summary>
/// <param name="Latitude">Latitude in degrees, -90 to 90.</param>
/// <param name="Longitude">Longitude in degrees, -180 to 180.</param>
/// <param name="Depth">Depth in km, 0 or more. NaN means the depth is unknown.</param>
/// <param name="Magnitude">JMA magnitude (Mj). NaN means the magnitude is unknown.</param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Hypocenter(
    double Latitude, double Longitude, double Depth, double Magnitude);
