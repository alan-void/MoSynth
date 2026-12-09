using System;
using System.Collections.Generic;
using UnityEngine;

namespace AnimationTools.Editor
{
    /// <summary>
    /// Pure geometry helpers for signal plots: Y-range fitting, 1-2-5 axis ticks, and pixel-column
    /// min/max downsampling so long clips stay O(pixel width) without losing spikes.
    /// </summary>
    public static class PlotDownsampler
    {
        private const float MinSpan = 1e-4f;
        private const float VerticalPaddingFraction = 0.08f;

        /// <summary>
        /// Fits a Y range over all visible series in <c>[firstFrame, lastFrame]</c>, adding a small
        /// vertical margin so peaks do not sit on the lane border.
        /// </summary>
        public static bool TryComputeRange(IReadOnlyList<float[]> seriesValues,
            IReadOnlyList<bool> visibleFlags, int firstFrame, int lastFrame,
            out float min, out float max)
        {
            min = float.PositiveInfinity;
            max = float.NegativeInfinity;

            if (seriesValues == null || visibleFlags == null || lastFrame < firstFrame)
            {
                min = 0f;
                max = 1f;
                return false;
            }

            var count = Mathf.Min(seriesValues.Count, visibleFlags.Count);
            for (var s = 0; s < count; s++)
            {
                if (!visibleFlags[s]) continue;

                var values = seriesValues[s];
                if (values == null || values.Length == 0) continue;

                var start = Mathf.Clamp(firstFrame, 0, values.Length - 1);
                var end = Mathf.Clamp(lastFrame, start, values.Length - 1);
                for (var f = start; f <= end; f++)
                {
                    var v = values[f];
                    if (float.IsNaN(v) || float.IsInfinity(v)) continue;
                    if (v < min) min = v;
                    if (v > max) max = v;
                }
            }

            if (float.IsPositiveInfinity(min))
            {
                min = 0f;
                max = 1f;
                return false;
            }

            PadRange(ref min, ref max);
            return true;
        }

        /// <summary>Expands a range slightly so flat signals remain centred and readable.</summary>
        public static void PadRange(ref float min, ref float max)
        {
            if (max < min) (min, max) = (max, min);

            var span = max - min;
            if (span < MinSpan)
            {
                var pad = Mathf.Max(0.5f, Mathf.Abs(min) * 0.1f);
                min -= pad;
                max += pad;
                return;
            }

            var margin = span * VerticalPaddingFraction;
            min -= margin;
            max += margin;
        }

        /// <summary>Chooses 1-2-5 tick values inside <c>[min, max]</c>.</summary>
        public static void ComputeNiceTicks(float min, float max, int targetTickCount, List<float> results)
        {
            results.Clear();
            if (max <= min || targetTickCount <= 0) return;

            var span = max - min;
            var rawStep = span / Mathf.Max(1, targetTickCount);
            var magnitude = Mathf.Pow(10f, Mathf.Floor(Mathf.Log10(rawStep)));
            var normalized = rawStep / magnitude;

            float niceFraction;
            if (normalized <= 1.5f) niceFraction = 1f;
            else if (normalized <= 3.5f) niceFraction = 2f;
            else if (normalized <= 7.5f) niceFraction = 5f;
            else niceFraction = 10f;

            var step = niceFraction * magnitude;
            if (step <= 0f || float.IsNaN(step) || float.IsInfinity(step)) return;

            var firstIndex = Mathf.CeilToInt(min / step - 1e-4f);
            var lastIndex = Mathf.FloorToInt(max / step + 1e-4f);

            // Guard against pathological tiny steps from extreme float ranges.
            if (lastIndex - firstIndex > 64) return;

            for (var i = firstIndex; i <= lastIndex; i++)
            {
                var tick = i * step;
                if (Mathf.Abs(tick) < step * 1e-4f) tick = 0f;
                if (tick >= min && tick <= max) results.Add(tick);
            }
        }

        /// <summary>
        /// Builds screen-space polyline points for <paramref name="values"/> over
        /// <c>[firstFrame, lastFrame]</c>. Emits one vertex per frame when zoomed in, and a
        /// chronologically ordered (min, max) pair per pixel column when zoomed out so peaks never
        /// vanish between samples.
        /// </summary>
        public static void BuildPolyline(float[] values, int firstFrame, int lastFrame,
            in ClipTimeAxis axis, Rect plotRect, float minY, float maxY, List<Vector3> points)
        {
            points.Clear();
            if (values == null || values.Length == 0 || lastFrame < firstFrame) return;

            var start = Mathf.Clamp(firstFrame, 0, values.Length - 1);
            var end = Mathf.Clamp(lastFrame, start, values.Length - 1);
            var spanY = Mathf.Max(MinSpan, maxY - minY);

            float ValueToY(float v)
            {
                var t = Mathf.Clamp01((v - minY) / spanY);
                return Mathf.Lerp(plotRect.yMax, plotRect.yMin, t);
            }

            // Zoomed in: draw every visible frame verbatim.
            if (axis.pixelsPerFrame >= 0.75f)
            {
                for (var f = start; f <= end; f++)
                {
                    var v = values[f];
                    if (float.IsNaN(v) || float.IsInfinity(v)) continue;
                    points.Add(new Vector3(axis.FrameToX(f), ValueToY(v), 0f));
                }
                return;
            }

            // Zoomed out: bucket frames by pixel column and preserve both extrema in order.
            var hasBucket = false;
            var bucketPx = 0;
            var minVal = 0f;
            var maxVal = 0f;
            var minFrame = 0;
            var maxFrame = 0;

            void FlushBucket()
            {
                if (!hasBucket) return;

                var x = bucketPx + 0.5f;
                if (minFrame == maxFrame)
                {
                    points.Add(new Vector3(x, ValueToY(minVal), 0f));
                }
                else if (minFrame < maxFrame)
                {
                    points.Add(new Vector3(x, ValueToY(minVal), 0f));
                    points.Add(new Vector3(x, ValueToY(maxVal), 0f));
                }
                else
                {
                    points.Add(new Vector3(x, ValueToY(maxVal), 0f));
                    points.Add(new Vector3(x, ValueToY(minVal), 0f));
                }
            }

            for (var f = start; f <= end; f++)
            {
                var v = values[f];
                if (float.IsNaN(v) || float.IsInfinity(v)) continue;

                var px = Mathf.FloorToInt(axis.FrameToX(f));
                if (!hasBucket)
                {
                    hasBucket = true;
                    bucketPx = px;
                    minVal = maxVal = v;
                    minFrame = maxFrame = f;
                    continue;
                }

                if (px != bucketPx)
                {
                    FlushBucket();
                    bucketPx = px;
                    minVal = maxVal = v;
                    minFrame = maxFrame = f;
                    continue;
                }

                if (v < minVal) { minVal = v; minFrame = f; }
                if (v > maxVal) { maxVal = v; maxFrame = f; }
            }

            FlushBucket();
        }
    }
}
