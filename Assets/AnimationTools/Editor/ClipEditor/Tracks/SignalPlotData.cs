using System;
using System.Collections.Generic;
using UnityEngine;

namespace AnimationTools.Editor
{
    public enum PlotTarget
    {
        Bone,
        SimulationFrame
    }

    public enum PlotSpace
    {
        World,
        CharacterFrame,
        Local
    }

    public enum PlotQuantity
    {
        Position,
        Velocity,
        Rotation,
        AngularVelocity
    }

    public enum PlotChannel
    {
        X,
        Y,
        Z,
        Horizontal,
        Magnitude,
        Yaw,
        Pitch,
        Roll
    }

    public enum PlotScaleMode
    {
        AutoClip,
        AutoVisible,
        Fixed
    }

    /// <summary>One curve plotted inside a <see cref="SignalPlotConfig"/> lane.</summary>
    [Serializable]
    public sealed class SignalPlotSeries
    {
        public bool visible = true;
        public Color color = new(0.30f, 0.78f, 0.98f, 1f);
        public PlotTarget target = PlotTarget.Bone;
        public string boneName = string.Empty;
        public PlotSpace space = PlotSpace.World;
        public PlotQuantity quantity = PlotQuantity.Position;
        public PlotChannel channel = PlotChannel.Y;
        public bool unwrapAngles;

        public SignalPlotSeries() { }

        public SignalPlotSeries(PlotTarget target, string boneName, PlotSpace space,
            PlotQuantity quantity, PlotChannel channel, Color color, bool unwrapAngles = false)
        {
            this.target = target;
            this.boneName = boneName ?? string.Empty;
            this.space = space;
            this.quantity = quantity;
            this.channel = channel;
            this.color = color;
            this.unwrapAngles = unwrapAngles;
        }

        /// <summary>Keeps space and channel valid for the current target and quantity.</summary>
        public void Sanitize()
        {
            if (target == PlotTarget.SimulationFrame)
            {
                if (quantity == PlotQuantity.Position) space = PlotSpace.World;
                else if (quantity == PlotQuantity.Velocity && space == PlotSpace.Local) space = PlotSpace.CharacterFrame;
                else if (quantity is PlotQuantity.Rotation or PlotQuantity.AngularVelocity)
                {
                    space = PlotSpace.World;
                    channel = PlotChannel.Yaw;
                    return;
                }
            }

            if (!IsValidChannel(quantity, channel))
            {
                channel = DefaultChannel(quantity);
            }
        }

        public static bool IsValidChannel(PlotQuantity quantity, PlotChannel channel) => quantity switch
        {
            PlotQuantity.Position or PlotQuantity.Velocity =>
                channel is PlotChannel.X or PlotChannel.Y or PlotChannel.Z
                    or PlotChannel.Horizontal or PlotChannel.Magnitude,
            PlotQuantity.Rotation =>
                channel is PlotChannel.Yaw or PlotChannel.Pitch or PlotChannel.Roll,
            PlotQuantity.AngularVelocity =>
                channel is PlotChannel.Yaw or PlotChannel.Pitch or PlotChannel.Roll or PlotChannel.Magnitude,
            _ => false
        };

        public static PlotChannel DefaultChannel(PlotQuantity quantity) => quantity switch
        {
            PlotQuantity.Position => PlotChannel.Y,
            PlotQuantity.Velocity => PlotChannel.Magnitude,
            PlotQuantity.Rotation => PlotChannel.Yaw,
            PlotQuantity.AngularVelocity => PlotChannel.Yaw,
            _ => PlotChannel.Y
        };

        public string ShortLabel()
        {
            var subject = target == PlotTarget.SimulationFrame
                ? "Root"
                : string.IsNullOrEmpty(boneName) ? "(bone)" : boneName;

            var qty = quantity switch
            {
                PlotQuantity.Position => "Pos",
                PlotQuantity.Velocity => "Vel",
                PlotQuantity.Rotation => "Rot",
                PlotQuantity.AngularVelocity => "AngVel",
                _ => quantity.ToString()
            };

            var ch = channel switch
            {
                PlotChannel.Horizontal => "XZ",
                PlotChannel.Magnitude => "Mag",
                _ => channel.ToString()
            };

            var spaceTag = target == PlotTarget.SimulationFrame && quantity != PlotQuantity.Velocity
                ? string.Empty
                : space switch
                {
                    PlotSpace.World => "W",
                    PlotSpace.CharacterFrame => "F",
                    PlotSpace.Local => "L",
                    _ => string.Empty
                };

            return string.IsNullOrEmpty(spaceTag)
                ? $"{subject} {qty}.{ch}"
                : $"{subject} {qty}.{ch} ({spaceTag})";
        }
    }

    /// <summary>
    /// Window-owned configuration for one signal-plot lane. Held on the editor window rather than on
    /// the clip asset so diagnostic plots never dirty or serialize into animation assets.
    /// </summary>
    [Serializable]
    public sealed class SignalPlotConfig
    {
        public static readonly Color[] Palette =
        {
            new(0.30f, 0.78f, 0.98f, 1f),
            new(0.98f, 0.56f, 0.24f, 1f),
            new(0.45f, 0.88f, 0.48f, 1f),
            new(0.92f, 0.42f, 0.68f, 1f),
            new(0.96f, 0.84f, 0.30f, 1f),
            new(0.68f, 0.55f, 0.98f, 1f)
        };

        public string title = string.Empty;
        public PlotScaleMode scaleMode = PlotScaleMode.AutoClip;
        public float fixedMin;
        public float fixedMax = 1f;
        public bool showReferenceLine;
        public float referenceValue;
        public bool showBonesInPreview = true;

        public bool visible = true;
        public float laneHeight = 110f;
        public bool heightIsUserSet;

        public List<SignalPlotSeries> series = new();

        public Color NextSeriesColor() => Palette[series.Count % Palette.Length];

        public string ResolveTitle()
        {
            if (!string.IsNullOrWhiteSpace(title)) return title;
            if (series == null || series.Count == 0) return "Signal Plot";

            var first = series[0].ShortLabel();
            return series.Count == 1 ? first : $"{first} +{series.Count - 1}";
        }

        public string Describe()
        {
            if (series == null || series.Count == 0) return "No series";

            var visibleCount = 0;
            foreach (var s in series)
            {
                if (s != null && s.visible) visibleCount++;
            }

            var unit = SignalPlotEvaluator.SharedUnit(series);
            var suffix = string.IsNullOrEmpty(unit) ? string.Empty : $" ({unit})";
            return visibleCount == series.Count
                ? $"{series.Count} {(series.Count == 1 ? "series" : "series")}{suffix}"
                : $"{visibleCount}/{series.Count} shown{suffix}";
        }
    }
}
