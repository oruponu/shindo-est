// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

namespace ShindoEst;

/// <summary>The bytes or the file are not a model file this library can read.</summary>
public sealed class ModelFileException : ShindoEstException
{
    internal ModelFileException(int errorCode, string message)
        : base(errorCode, message)
    {
    }
}
