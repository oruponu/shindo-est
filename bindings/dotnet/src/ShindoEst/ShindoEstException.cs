// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;

namespace ShindoEst;

/// <summary>
/// The native library returned an error code. <see cref="InputException"/> and
/// <see cref="ModelFileException"/> derive from this class. It is thrown itself for a code with
/// no dedicated exception type: 1 to 6, which calls made by this binding should never result
/// in, 99 for a panic in the library, or a code this binding does not recognize.
/// </summary>
public class ShindoEstException : Exception
{
    /// <summary>The error code of shindo_est.h.</summary>
    public int ErrorCode { get; }

    internal ShindoEstException(int errorCode, string message)
        : base(message)
    {
        ErrorCode = errorCode;
    }
}
