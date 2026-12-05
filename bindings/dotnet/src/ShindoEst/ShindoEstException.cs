// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;

namespace ShindoEst;

/// <summary>
/// The native library returned an error code that means a bug in this binding or the library.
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
