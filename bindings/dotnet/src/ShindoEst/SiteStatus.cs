// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

namespace ShindoEst;

/// <summary>The outcome of the prediction for one site.</summary>
public enum SiteStatus
{
    /// <summary>The site got an intensity.</summary>
    Ok = 0,

    /// <summary>
    /// The call is out of scope, as with an unknown depth or magnitude, so the site got no
    /// intensity.
    /// </summary>
    OutOfScope = 1,

    /// <summary>
    /// The site has an invalid latitude, longitude, ARV, or station term, so it got no
    /// intensity.
    /// </summary>
    InvalidInput = 2,
}
