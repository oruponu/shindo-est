// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>JMA seismic intensity classes.</summary>
public static class Intensity
{
    /// <summary>
    /// Returns the JMA intensity class of an instrumental intensity: 0 to 9 for "0", "1", "2",
    /// "3", "4", "5-", "5+", "6-", "6+", and "7", or -1 for NaN. Each class includes its lower
    /// bound, and the value is not rounded first.
    /// </summary>
    /// <param name="instrumental">The instrumental intensity.</param>
    /// <returns>The class, or -1 for NaN.</returns>
    /// <exception cref="IncompatibleLibraryException">
    /// The native library has an unsupported ABI version.
    /// </exception>
    public static int ClassOf(double instrumental)
    {
        Library.EnsureCompatible();
        return Native.IntensityClass(instrumental);
    }

    /// <summary>
    /// Returns the ASCII label of an intensity class 0 to 9, such as "5-", or null for any other
    /// value.
    /// </summary>
    /// <param name="intensityClass">The class, as <see cref="ClassOf"/> returns it.</param>
    /// <returns>The label, or null.</returns>
    /// <exception cref="IncompatibleLibraryException">
    /// The native library has an unsupported ABI version.
    /// </exception>
    public static string? Label(int intensityClass)
    {
        Library.EnsureCompatible();
        return Marshal.PtrToStringUTF8(Native.IntensityLabel(intensityClass));
    }
}
