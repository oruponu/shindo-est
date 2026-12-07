// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

namespace ShindoEst;

/// <summary>The hypocenter or the offset of a prediction is invalid.</summary>
public sealed class InputException : ShindoEstException
{
    internal InputException(int errorCode, string message)
        : base(errorCode, message)
    {
    }
}
