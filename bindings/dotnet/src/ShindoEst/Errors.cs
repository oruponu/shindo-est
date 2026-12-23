// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>Maps the error codes of shindo_est.h to exceptions.</summary>
internal static class Errors
{
    private const int InvalidHypocenterLatitude = 10;
    private const int InvalidInput = 15;
    private const int InvalidPath = 20;
    private const int Io = 21;
    private const int InvalidStationNumber = 22;
    private const int NotAModelFile = 30;
    private const int InvalidModelFile = 33;

    /// <summary>
    /// Throws the exception for <paramref name="code"/>, with <paramref name="path"/> before the
    /// message if there is one. Does nothing for 0.
    /// </summary>
    internal static void ThrowIfError(int code, string? path = null)
    {
        if (code == 0)
        {
            return;
        }
        string message = Marshal.PtrToStringUTF8(Native.ErrorMessage(code))!;
        if (path is not null)
        {
            message = $"{path}: {message}";
        }
        throw code switch
        {
            >= InvalidHypocenterLatitude and <= InvalidInput => new InputException(code, message),
            InvalidPath or InvalidStationNumber => new ArgumentException(message),
            Io => new IOException(message),
            >= NotAModelFile and <= InvalidModelFile => new ModelFileException(code, message),
            _ => new ShindoEstException(code, message),
        };
    }
}
