// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>
/// A place where the intensity is predicted. A model uses either the ARV or the station term, but
/// both must be valid for every model. The feature_names line of <see cref="Model.Manifest"/> has
/// log_arv if the model uses the ARV, and station_term if it uses the station term.
/// </summary>
/// <param name="Latitude">Latitude in degrees, -90 to 90.</param>
/// <param name="Longitude">Longitude in degrees, -180 to 180.</param>
/// <param name="Arv">
/// Amplification of peak ground velocity relative to engineering bedrock. Must be finite and
/// positive.
/// </param>
/// <param name="StationTerm">
/// Station term: an estimate of the typical difference between the instrumental intensity at a
/// station and the intensity expected there from observations at nearby stations. Positive if the
/// station typically records a higher intensity than expected.
/// <see cref="Model.StationTerm"/> looks it up by station number. Must be finite; 0 if unknown.
/// </param>
[StructLayout(LayoutKind.Sequential)]
public readonly record struct Site(
    double Latitude, double Longitude, double Arv, double StationTerm = 0.0);
