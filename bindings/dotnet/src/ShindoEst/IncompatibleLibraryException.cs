// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;

namespace ShindoEst;

/// <summary>
/// The native library has an ABI version this assembly does not support.
/// </summary>
public sealed class IncompatibleLibraryException : Exception
{
    /// <summary>The ABI version the native library reports.</summary>
    public int ActualAbiVersion { get; }

    internal IncompatibleLibraryException(string message, int actualAbiVersion)
        : base(message)
    {
        ActualAbiVersion = actualAbiVersion;
    }
}
