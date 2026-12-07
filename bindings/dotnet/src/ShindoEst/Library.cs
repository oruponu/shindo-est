// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Globalization;
using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>Information about the native shindo_est_ffi library.</summary>
public static class Library
{
    /// <summary>The ABI version of the native library this assembly supports.</summary>
    public const int SupportedAbiVersion = 1;

    private static readonly Lazy<int> _actualAbiVersion = new(() => (int)Native.AbiVersion());

    /// <summary>
    /// The ABI version the native library reports. It is not checked against
    /// <see cref="SupportedAbiVersion"/>.
    /// </summary>
    public static int AbiVersion => (int)Native.AbiVersion();

    /// <summary>
    /// The version of the native library, such as "0.1.0". It is not checked against the ABI
    /// version.
    /// </summary>
    public static string Version => Marshal.PtrToStringUTF8(Native.Version())!;

    /// <summary>
    /// Throws if the native library has an unsupported ABI version. It reads the version once.
    /// </summary>
    internal static void EnsureCompatible()
    {
        CheckAbiVersion(_actualAbiVersion.Value);
    }

    /// <summary>
    /// Throws <see cref="IncompatibleLibraryException"/> if <paramref name="actual"/>, the ABI
    /// version the native library reports, is not <see cref="SupportedAbiVersion"/>.
    /// </summary>
    internal static void CheckAbiVersion(int actual)
    {
        if (actual != SupportedAbiVersion)
        {
            throw new IncompatibleLibraryException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"The shindo_est_ffi library has ABI version {actual}, but this assembly " +
                    $"supports ABI version {SupportedAbiVersion}."),
                actual);
        }
    }
}
