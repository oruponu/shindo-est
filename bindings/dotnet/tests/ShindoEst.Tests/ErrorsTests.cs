// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace ShindoEst.Tests;

[TestClass]
public class ErrorsTests
{
    [TestMethod]
    public void CodeZeroDoesNotThrow()
    {
        Errors.ThrowIfError(0);
        Errors.ThrowIfError(0, "model.bin");
    }

    [TestMethod]
    [DataRow(1, typeof(ShindoEstException))]
    [DataRow(2, typeof(ShindoEstException))]
    [DataRow(3, typeof(ShindoEstException))]
    [DataRow(4, typeof(ShindoEstException))]
    [DataRow(5, typeof(ShindoEstException))]
    [DataRow(6, typeof(ShindoEstException))]
    [DataRow(10, typeof(InputException))]
    [DataRow(11, typeof(InputException))]
    [DataRow(12, typeof(InputException))]
    [DataRow(13, typeof(InputException))]
    [DataRow(14, typeof(InputException))]
    [DataRow(15, typeof(InputException))]
    [DataRow(20, typeof(ArgumentException))]
    [DataRow(21, typeof(IOException))]
    [DataRow(22, typeof(ArgumentException))]
    [DataRow(30, typeof(ModelFileException))]
    [DataRow(31, typeof(ModelFileException))]
    [DataRow(32, typeof(ModelFileException))]
    [DataRow(33, typeof(ModelFileException))]
    [DataRow(9, typeof(ShindoEstException))]
    [DataRow(16, typeof(ShindoEstException))]
    [DataRow(19, typeof(ShindoEstException))]
    [DataRow(23, typeof(ShindoEstException))]
    [DataRow(29, typeof(ShindoEstException))]
    [DataRow(34, typeof(ShindoEstException))]
    [DataRow(99, typeof(ShindoEstException))]
    [DataRow(1000, typeof(ShindoEstException))]
    [DataRow(-1, typeof(ShindoEstException))]
    public void CodesMapToExceptions(int code, Type expected)
    {
        var error = Assert.Throws<Exception>(() => Errors.ThrowIfError(code));

        Assert.AreEqual(expected, error.GetType(), error.Message);
        Assert.AreEqual(Marshal.PtrToStringUTF8(Native.ErrorMessage(code)), error.Message);
        if (error is ShindoEstException shindoEstError)
        {
            Assert.AreEqual(code, shindoEstError.ErrorCode);
        }
    }
}
