// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace ShindoEst.Tests;

[TestClass]
public class LayoutTests
{
    [TestMethod]
    public void StructsMatchTheCLayout()
    {
        Assert.AreEqual(32, Unsafe.SizeOf<Hypocenter>());
        Assert.AreEqual(32, Unsafe.SizeOf<Site>());
        Assert.AreEqual(32, Unsafe.SizeOf<SiteResult>());
        Assert.AreEqual(24, Unsafe.SizeOf<Native.Options>());

        CheckFields(
            typeof(Hypocenter),
            ("<Latitude>k__BackingField", typeof(double), 0),
            ("<Longitude>k__BackingField", typeof(double), 8),
            ("<Depth>k__BackingField", typeof(double), 16),
            ("<Magnitude>k__BackingField", typeof(double), 24));
        CheckFields(
            typeof(Site),
            ("<Latitude>k__BackingField", typeof(double), 0),
            ("<Longitude>k__BackingField", typeof(double), 8),
            ("<Arv>k__BackingField", typeof(double), 16),
            ("<StationTerm>k__BackingField", typeof(double), 24));
        CheckFields(
            typeof(SiteResult),
            ("<Status>k__BackingField", typeof(SiteStatus), 0),
            ("<IntensityClass>k__BackingField", typeof(int), 4),
            ("<Instrumental>k__BackingField", typeof(double), 8),
            ("<Probability>k__BackingField", typeof(double), 16),
            ("<Regression>k__BackingField", typeof(double), 24));
        CheckFields(
            typeof(Native.Options),
            ("Size", typeof(ulong), 0),
            ("Offset", typeof(double), 8),
            ("MaxThreads", typeof(uint), 16),
            ("Reserved", typeof(uint), 20));
        Assert.AreEqual(typeof(int), Enum.GetUnderlyingType(typeof(SiteStatus)));
    }

    private static void CheckFields(
        Type type, params (string Name, Type Type, int Offset)[] expected)
    {
        // The compiler emits the backing fields of a record struct in declaration
        // order, and the order of reflection follows it.
        FieldInfo[] fields = type.GetFields(
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        Assert.HasCount(expected.Length, fields, type.Name);
        for (int i = 0; i < expected.Length; i++)
        {
            string where = $"{type.Name} field {i}";
            Assert.AreEqual(expected[i].Name, fields[i].Name, where);
            Assert.AreEqual(expected[i].Type, fields[i].FieldType, where);
            Assert.AreEqual(expected[i].Offset, (int)Marshal.OffsetOf(type, fields[i].Name), where);
        }
    }
}
