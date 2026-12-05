// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>A place where the intensity is predicted.</summary>
/// <param name="Latitude">Latitude in degrees, -90 to 90.</param>
/// <param name="Longitude">Longitude in degrees, -180 to 180.</param>
/// <param name="Arv">
/// Amplification of peak ground velocity relative to engineering bedrock. Must be finite and
/// positive.
/// </param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Site(double Latitude, double Longitude, double Arv);
