using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEditor;
using UnityEngine;

namespace AnimationTools.Editor
{
    /// <summary>
    /// View-only timeline track that overlays one or more evaluated animation signals on a shared
    /// Y-axis. Backed by a window-owned <see cref="SignalPlotConfig"/> rather than a clip component,
    /// so adding or editing plots never dirties the clip asset.
    /// </summary>
    public sealed class SignalPlotTrack : AnimationClipComponentTrack
    {
        private const float PlotTopPadding = 8f;
        private const float PlotBottomPadding = 8f;
        private const float LineWidth = 2f;
        private const float DotSize = 5f;
        private const float PreviewMarkerRadius = 0.035f;

        private static readonly Color Background = new(0.14f, 0.14f, 0.15f, 1f);
        private static readonly Color GridLine = new(1f, 1f, 1f, 0.08f);
        private static readonly Color ZeroLine = new(1f, 1f, 1f, 0.24f);
        private static readonly Color ReferenceLineColour = new(0.95f, 0.78f, 0.25f, 0.85f);
        private static readonly Color HoverLineColour = new(1f, 1f, 1f, 0.25f);
        private static readonly Color AxisLabelColour = new(0.70f, 0.70f, 0.72f, 1f);
        private static readonly Color LegendBackground = new(0.10f, 0.10f, 0.11f, 0.80f);

        private static readonly PlotChannel[] VectorChannels =
        {
            PlotChannel.X, PlotChannel.Y, PlotChannel.Z, PlotChannel.Horizontal, PlotChannel.Magnitude
        };

        private static readonly PlotChannel[] RotationChannels =
        {
            PlotChannel.Yaw, PlotChannel.Pitch, PlotChannel.Roll
        };

        private static readonly PlotChannel[] AngularVelocityChannels =
        {
            PlotChannel.Yaw, PlotChannel.Pitch, PlotChannel.Roll, PlotChannel.Magnitude
        };

        private static readonly PlotSpace[] BoneSpaces =
        {
            PlotSpace.World, PlotSpace.CharacterFrame, PlotSpace.Local
        };

        private static readonly PlotSpace[] SimFrameVelocitySpaces =
        {
            PlotSpace.World, PlotSpace.CharacterFrame
        };

        private readonly SignalPlotConfig _config;
        private readonly Action _onConfigChanged;

        private readonly List<float[]> _cachedValues = new();
        private readonly List<bool> _cachedVisible = new();
        private readonly List<string> _cachedErrors = new();
        private readonly List<float> _cachedClipMin = new();
        private readonly List<float> _cachedClipMax = new();
        private readonly List<float> _ticks = new();
        private readonly List<Vector3> _polyline = new();

        private int _configVersion;
        private int _cachedVersion = int.MinValue;
        private AnnotatedAnimationClip _cachedClip;
        private int _hoveredFrame = -1;

        public SignalPlotTrack(SignalPlotConfig config, Action onConfigChanged = null)
        {
            _config = config ?? new SignalPlotConfig();
            _onConfigChanged = onConfigChanged;
        }

        public SignalPlotConfig Config => _config;

        public override string Title => _config.ResolveTitle();

        public override string Summary => _config.Describe();

        public override float DefaultLaneHeight => 110f;

        public override bool DrawsPreviewOverlay => _config.showBonesInPreview && _config.series.Count > 0;

        public void Invalidate()
        {
            _configVersion++;
            _onConfigChanged?.Invoke();
            Editor?.Repaint();
        }

        public override void DrawTrack(in TrackDrawContext context)
        {
            if (context.Editor == null || context.Editor.ClipFrameCount <= 0) return;

            var laneRect = context.LaneRect;
            UpdateHover(laneRect, context.Axis, context.Editor);

            if (Event.current.type != EventType.Repaint) return;

            RefreshCaches(context.Editor);

            EditorGUI.DrawRect(laneRect, Background);

            var plotRect = new Rect(
                laneRect.x,
                laneRect.y + PlotTopPadding,
                laneRect.width,
                Mathf.Max(4f, laneRect.height - PlotTopPadding - PlotBottomPadding));

            var hasRange = ResolveYRange(context.FirstVisibleClipFrame, context.LastVisibleClipFrame,
                out var minY, out var maxY);

            if (!hasRange)
            {
                var emptyMessage = _config.series.Count == 0
                    ? "Select this lane to add series or pick a preset."
                    : "No visible series evaluated on this clip.";
                GUI.Label(laneRect, emptyMessage, EditorStyles.centeredGreyMiniLabel);
                return;
            }

            var unit = SignalPlotEvaluator.SharedUnit(_config.series);
            DrawGrid(laneRect, plotRect, minY, maxY, unit);

            if (_config.showReferenceLine && _config.referenceValue >= minY && _config.referenceValue <= maxY)
            {
                DrawReferenceLine(plotRect, minY, maxY, _config.referenceValue, unit);
            }

            DrawSeriesCurves(context, laneRect, plotRect, minY, maxY);

            var readoutFrame = _hoveredFrame >= 0 ? _hoveredFrame : context.PlayheadClipFrame;
            if (_hoveredFrame >= 0)
            {
                var hoverX = Mathf.Round(context.Axis.FrameToX(_hoveredFrame));
                if (hoverX >= laneRect.xMin && hoverX <= laneRect.xMax)
                {
                    EditorGUI.DrawRect(new Rect(hoverX, laneRect.y, 1f, laneRect.height), HoverLineColour);
                }
            }

            DrawReadoutMarkers(context.Axis, plotRect, minY, maxY, readoutFrame);
            DrawLegend(laneRect, readoutFrame, _hoveredFrame >= 0);
        }

        private void UpdateHover(Rect laneRect, in ClipTimeAxis axis, ClipEditorContext editor)
        {
            var e = Event.current;
            if (e.type is not (EventType.MouseMove or EventType.Repaint)) return;

            var nextHover = laneRect.Contains(e.mousePosition)
                ? Mathf.Clamp(Mathf.RoundToInt(axis.XToFrame(e.mousePosition.x)), 0, editor.ClipFrameCount - 1)
                : -1;

            if (nextHover != _hoveredFrame)
            {
                _hoveredFrame = nextHover;
                editor.Repaint();
            }
        }

        private void RefreshCaches(ClipEditorContext editor)
        {
            var clip = editor.Clip;
            var version = editor.DataVersion * 397 ^ _configVersion;
            if (version == _cachedVersion && ReferenceEquals(clip, _cachedClip) &&
                _cachedValues.Count == _config.series.Count)
            {
                return;
            }

            _cachedVersion = version;
            _cachedClip = clip;

            _cachedValues.Clear();
            _cachedVisible.Clear();
            _cachedErrors.Clear();
            _cachedClipMin.Clear();
            _cachedClipMax.Clear();

            // Cast to base SkeletonAnimation so evaluation always spans the whole clip, not the slice.
            SkeletonAnimation rawClip = clip;
            for (var i = 0; i < _config.series.Count; i++)
            {
                var s = _config.series[i];
                s?.Sanitize();

                var visible = s != null && s.visible;
                _cachedVisible.Add(visible);

                string error = null;
                if (s != null && SignalPlotEvaluator.TryEvaluate(rawClip, s, out var values, out error))
                {
                    _cachedValues.Add(values);
                    _cachedErrors.Add(null);

                    var min = float.PositiveInfinity;
                    var max = float.NegativeInfinity;
                    for (var f = 0; f < values.Length; f++)
                    {
                        var v = values[f];
                        if (float.IsNaN(v) || float.IsInfinity(v)) continue;
                        if (v < min) min = v;
                        if (v > max) max = v;
                    }

                    _cachedClipMin.Add(float.IsPositiveInfinity(min) ? 0f : min);
                    _cachedClipMax.Add(float.IsNegativeInfinity(max) ? 0f : max);
                }
                else
                {
                    _cachedValues.Add(null);
                    _cachedErrors.Add(error ?? "Evaluation failed.");
                    _cachedClipMin.Add(0f);
                    _cachedClipMax.Add(0f);
                }
            }
        }

        private bool ResolveYRange(int firstVisibleFrame, int lastVisibleFrame, out float minY, out float maxY)
        {
            if (_config.scaleMode == PlotScaleMode.Fixed)
            {
                minY = _config.fixedMin;
                maxY = _config.fixedMax;
                if (maxY <= minY) maxY = minY + 1f;
                return HasAnyVisibleData();
            }

            var start = _config.scaleMode == PlotScaleMode.AutoVisible ? firstVisibleFrame : 0;
            var end = _config.scaleMode == PlotScaleMode.AutoVisible
                ? lastVisibleFrame
                : Mathf.Max(0, (Editor?.ClipFrameCount ?? 1) - 1);

            return PlotDownsampler.TryComputeRange(_cachedValues, _cachedVisible, start, end, out minY, out maxY);
        }

        private bool HasAnyVisibleData()
        {
            for (var i = 0; i < _cachedValues.Count; i++)
            {
                if (_cachedVisible[i] && _cachedValues[i] != null && _cachedValues[i].Length > 0) return true;
            }

            return false;
        }

        private void DrawGrid(Rect laneRect, Rect plotRect, float minY, float maxY, string unit)
        {
            var targetTicks = Mathf.Clamp(Mathf.FloorToInt(plotRect.height / 24f), 2, 6);
            PlotDownsampler.ComputeNiceTicks(minY, maxY, targetTicks, _ticks);

            var labelStyle = new GUIStyle(EditorStyles.miniLabel)
            {
                alignment = TextAnchor.MiddleRight,
                normal = { textColor = AxisLabelColour }
            };

            var span = maxY - minY;
            var unitSuffix = string.IsNullOrEmpty(unit) ? string.Empty : $" {unit}";

            foreach (var tick in _ticks)
            {
                var y = Mathf.Round(Mathf.Lerp(plotRect.yMax, plotRect.yMin, (tick - minY) / span));
                var isZero = Mathf.Approximately(tick, 0f);

                EditorGUI.DrawRect(new Rect(laneRect.x, y, laneRect.width, 1f), isZero ? ZeroLine : GridLine);

                var labelRect = new Rect(laneRect.xMax - 74f, y - 8f, 70f, 16f);
                GUI.Label(labelRect, $"{tick:0.###}{unitSuffix}", labelStyle);
            }
        }

        private static void DrawReferenceLine(Rect plotRect, float minY, float maxY, float value, string unit)
        {
            var y = Mathf.Round(Mathf.Lerp(plotRect.yMax, plotRect.yMin, (value - minY) / (maxY - minY)));
            EditorGUI.DrawRect(new Rect(plotRect.x, y, plotRect.width, 1f), ReferenceLineColour);

            var style = new GUIStyle(EditorStyles.miniLabel)
            {
                alignment = TextAnchor.MiddleRight,
                normal = { textColor = ReferenceLineColour }
            };
            var suffix = string.IsNullOrEmpty(unit) ? string.Empty : $" {unit}";
            GUI.Label(new Rect(plotRect.xMax - 90f, y - 14f, 86f, 14f), $"ref {value:0.###}{suffix}", style);
        }

        private void DrawSeriesCurves(in TrackDrawContext context, Rect laneRect, Rect plotRect,
            float minY, float maxY)
        {
            var localPlotRect = new Rect(0f, plotRect.y - laneRect.y, plotRect.width, plotRect.height);
            var previousColor = Handles.color;

            GUI.BeginClip(laneRect);
            try
            {
                for (var i = 0; i < _config.series.Count; i++)
                {
                    if (!_cachedVisible[i]) continue;

                    var values = _cachedValues[i];
                    if (values == null || values.Length < 2) continue;

                    PlotDownsampler.BuildPolyline(values, context.FirstVisibleClipFrame,
                        context.LastVisibleClipFrame, context.Axis, localPlotRect, minY, maxY, _polyline);

                    if (_polyline.Count < 2) continue;

                    for (var p = 0; p < _polyline.Count; p++)
                    {
                        var pt = _polyline[p];
                        pt.x -= laneRect.x;
                        _polyline[p] = pt;
                    }

                    Handles.color = _config.series[i].color;
                    Handles.DrawAAPolyLine(LineWidth, _polyline.ToArray());
                }
            }
            finally
            {
                GUI.EndClip();
                Handles.color = previousColor;
            }
        }

        private void DrawReadoutMarkers(in ClipTimeAxis axis, Rect plotRect, float minY, float maxY, int frame)
        {
            var x = axis.FrameToX(frame);
            if (x < plotRect.xMin || x > plotRect.xMax) return;

            var span = Mathf.Max(1e-4f, maxY - minY);
            var half = DotSize * 0.5f;

            for (var i = 0; i < _config.series.Count; i++)
            {
                if (!_cachedVisible[i]) continue;

                var values = _cachedValues[i];
                if (values == null || frame < 0 || frame >= values.Length) continue;

                var v = values[frame];
                if (float.IsNaN(v) || float.IsInfinity(v)) continue;

                var y = Mathf.Lerp(plotRect.yMax, plotRect.yMin, Mathf.Clamp01((v - minY) / span));
                EditorGUI.DrawRect(new Rect(x - half, y - half, DotSize, DotSize), _config.series[i].color);
            }
        }

        private void DrawLegend(Rect laneRect, int frame, bool isHover)
        {
            var style = new GUIStyle(EditorStyles.miniLabel)
            {
                normal = { textColor = new Color(0.92f, 0.92f, 0.94f, 1f) },
                padding = new RectOffset(0, 0, 0, 0)
            };

            var lineHeight = 14f;
            var shown = 0;
            var maxWidth = 0f;

            for (var i = 0; i < _config.series.Count; i++)
            {
                if (!_cachedVisible[i] || _cachedValues[i] == null) continue;
                shown++;
            }

            if (shown == 0) return;

            var lines = new List<(Color colour, string text)>(shown);
            for (var i = 0; i < _config.series.Count; i++)
            {
                if (!_cachedVisible[i]) continue;

                var values = _cachedValues[i];
                if (values == null || frame < 0 || frame >= values.Length) continue;

                var s = _config.series[i];
                var unit = SignalPlotEvaluator.UnitFor(s.quantity);
                var frameSuffix = isHover && lines.Count == 0 ? $"  [f {frame}]" : string.Empty;
                var text = $"{s.ShortLabel()}: {values[frame]:0.###} {unit}{frameSuffix}";
                maxWidth = Mathf.Max(maxWidth, style.CalcSize(new GUIContent(text)).x);
                lines.Add((s.color, text));
            }

            var boxWidth = Mathf.Min(laneRect.width - 80f, maxWidth + 20f);
            var boxHeight = lines.Count * lineHeight + 4f;
            if (boxWidth <= 24f || boxHeight > laneRect.height) return;

            var boxRect = new Rect(laneRect.x + 4f, laneRect.y + 3f, boxWidth, boxHeight);
            EditorGUI.DrawRect(boxRect, LegendBackground);

            for (var i = 0; i < lines.Count; i++)
            {
                var rowY = boxRect.y + 2f + i * lineHeight;
                EditorGUI.DrawRect(new Rect(boxRect.x + 4f, rowY + 4f, 8f, 6f), lines[i].colour);
                GUI.Label(new Rect(boxRect.x + 16f, rowY, boxRect.width - 18f, lineHeight),
                    lines[i].text, style);
            }
        }

        public override void DrawPreviewOverlay(in TrackOverlayContext context)
        {
            if (!_config.showBonesInPreview || context.Editor == null) return;

            var skeleton = context.Editor.Clip?.Skeleton;
            if (skeleton == null || !skeleton.IsSet) return;

            for (var i = 0; i < _config.series.Count; i++)
            {
                var s = _config.series[i];
                if (s == null || !s.visible || s.target != PlotTarget.Bone) continue;

                var boneIndex = SignalPlotEvaluator.FindBoneIndex(skeleton, s.boneName);
                if (boneIndex < 0 || boneIndex >= context.BonePositions.Length) continue;

                context.Draw.DrawWireSphere(context.BonePositions[boneIndex], PreviewMarkerRadius, s.color);
            }
        }

        public override void DrawInspector(in TrackInspectorContext context)
        {
            var editor = context.Editor;
            if (editor == null || !editor.IsValid) return;

            RefreshCaches(editor);

            EditorGUILayout.HelpBox("View-only plot: kept in the Clip Editor and never saved into the clip asset.",
                MessageType.None);

            using (var check = new EditorGUI.ChangeCheckScope())
            {
                _config.title = EditorGUILayout.TextField(
                    new GUIContent("Title", "Optional lane title; leave empty to name from its series"),
                    _config.title);

                _config.scaleMode = (PlotScaleMode)EditorGUILayout.EnumPopup("Y Scale", _config.scaleMode);
                if (_config.scaleMode == PlotScaleMode.Fixed)
                {
                    using (new EditorGUI.IndentLevelScope())
                    {
                        _config.fixedMin = EditorGUILayout.FloatField("Min", _config.fixedMin);
                        _config.fixedMax = EditorGUILayout.FloatField("Max", _config.fixedMax);
                    }
                }

                using (new EditorGUILayout.HorizontalScope())
                {
                    _config.showReferenceLine = EditorGUILayout.Toggle("Reference Line", _config.showReferenceLine);
                    using (new EditorGUI.DisabledScope(!_config.showReferenceLine))
                    {
                        _config.referenceValue = EditorGUILayout.FloatField(_config.referenceValue);
                    }
                }

                _config.showBonesInPreview = EditorGUILayout.Toggle("Mark Bones In Preview",
                    _config.showBonesInPreview);

                if (check.changed) Invalidate();
            }

            EditorGUILayout.Space(6f);

            using (new EditorGUILayout.HorizontalScope())
            {
                EditorGUILayout.LabelField("Series", EditorStyles.boldLabel);

                if (GUILayout.Button("Presets ▾", EditorStyles.miniButton, GUILayout.Width(72f)))
                {
                    ShowPresetsMenu(editor.Clip.Skeleton);
                }

                if (GUILayout.Button("+ Add", EditorStyles.miniButton, GUILayout.Width(52f)))
                {
                    AddDefaultSeries(editor.Clip.Skeleton);
                }
            }

            var skeleton = editor.Clip.Skeleton;
            var boneNames = CollectBoneNames(skeleton);
            var removeIndex = -1;

            for (var i = 0; i < _config.series.Count; i++)
            {
                if (DrawSeriesCard(i, _config.series[i], boneNames, editor.PlayheadClipFrame))
                {
                    removeIndex = i;
                }
            }

            if (removeIndex >= 0)
            {
                _config.series.RemoveAt(removeIndex);
                Invalidate();
            }
        }

        private bool DrawSeriesCard(int index, SignalPlotSeries series, string[] boneNames, int playheadFrame)
        {
            var remove = false;

            using (new EditorGUILayout.VerticalScope(EditorStyles.helpBox))
            {
                using (var check = new EditorGUI.ChangeCheckScope())
                {
                    using (new EditorGUILayout.HorizontalScope())
                    {
                        series.visible = EditorGUILayout.Toggle(series.visible, GUILayout.Width(16f));
                        series.color = EditorGUILayout.ColorField(GUIContent.none, series.color,
                            false, false, false, GUILayout.Width(34f));
                        EditorGUILayout.LabelField(series.ShortLabel(), EditorStyles.boldLabel);

                        if (GUILayout.Button("×", EditorStyles.miniButton, GUILayout.Width(22f)))
                        {
                            remove = true;
                        }
                    }

                    series.target = (PlotTarget)EditorGUILayout.EnumPopup("Target", series.target);

                    if (series.target == PlotTarget.Bone)
                    {
                        series.boneName = DrawBonePopup("Bone", series.boneName, boneNames);
                    }

                    series.quantity = (PlotQuantity)EditorGUILayout.EnumPopup("Quantity", series.quantity);
                    series.Sanitize();

                    DrawSpacePopup(series);
                    DrawChannelPopup(series);

                    if (series.quantity == PlotQuantity.Rotation)
                    {
                        series.unwrapAngles = EditorGUILayout.Toggle(
                            new GUIContent("Unwrap Angles", "Remove 360° wraps to show continuous turns"),
                            series.unwrapAngles);
                    }

                    if (check.changed)
                    {
                        series.Sanitize();
                        Invalidate();
                    }
                }

                if (index < _cachedErrors.Count && !string.IsNullOrEmpty(_cachedErrors[index]))
                {
                    EditorGUILayout.HelpBox(_cachedErrors[index], MessageType.Warning);
                }
                else if (index < _cachedValues.Count && _cachedValues[index] != null &&
                         playheadFrame >= 0 && playheadFrame < _cachedValues[index].Length)
                {
                    var unit = SignalPlotEvaluator.UnitFor(series.quantity);
                    var now = _cachedValues[index][playheadFrame];
                    EditorGUILayout.LabelField(
                        $"Now: {now:0.###} {unit}    Min: {_cachedClipMin[index]:0.###}    Max: {_cachedClipMax[index]:0.###}",
                        EditorStyles.miniLabel);
                }
            }

            return remove;
        }

        private static void DrawSpacePopup(SignalPlotSeries series)
        {
            if (series.target == PlotTarget.SimulationFrame)
            {
                if (series.quantity != PlotQuantity.Velocity) return;

                var idx = Array.IndexOf(SimFrameVelocitySpaces, series.space);
                if (idx < 0) idx = 0;
                var labels = new[] { "World", "Character Frame" };
                series.space = SimFrameVelocitySpaces[EditorGUILayout.Popup("Space", idx, labels)];
                return;
            }

            var boneIdx = Array.IndexOf(BoneSpaces, series.space);
            if (boneIdx < 0) boneIdx = 0;
            var boneLabels = new[] { "World", "Character Frame", "Local" };
            series.space = BoneSpaces[EditorGUILayout.Popup("Space", boneIdx, boneLabels)];
        }

        private static void DrawChannelPopup(SignalPlotSeries series)
        {
            if (series.target == PlotTarget.SimulationFrame &&
                series.quantity is PlotQuantity.Rotation or PlotQuantity.AngularVelocity)
            {
                using (new EditorGUI.DisabledScope(true))
                {
                    EditorGUILayout.TextField("Channel", "Yaw");
                }
                return;
            }

            var options = series.quantity switch
            {
                PlotQuantity.Rotation => RotationChannels,
                PlotQuantity.AngularVelocity => AngularVelocityChannels,
                _ => VectorChannels
            };

            var current = Array.IndexOf(options, series.channel);
            if (current < 0) current = 0;

            var labels = new string[options.Length];
            for (var i = 0; i < options.Length; i++) labels[i] = options[i].ToString();

            series.channel = options[EditorGUILayout.Popup("Channel", current, labels)];
        }

        private static string[] CollectBoneNames(Skeleton skeleton)
        {
            if (skeleton == null || !skeleton.IsSet || skeleton.BoneCount == 0) return Array.Empty<string>();

            var names = new string[skeleton.BoneCount];
            for (var i = 0; i < skeleton.BoneCount; i++) names[i] = skeleton.GetBone(i).Name;
            return names;
        }

        private static string DrawBonePopup(string label, string currentName, string[] boneNames)
        {
            if (boneNames.Length == 0) return EditorGUILayout.TextField(label, currentName);

            var currentIndex = Array.IndexOf(boneNames, currentName);
            if (currentIndex >= 0)
            {
                var next = EditorGUILayout.Popup(label, currentIndex, boneNames);
                return boneNames[next];
            }

            var missingLabel = string.IsNullOrEmpty(currentName) ? "(none)" : $"{currentName} (missing)";
            var options = new string[boneNames.Length + 1];
            options[0] = missingLabel;
            Array.Copy(boneNames, 0, options, 1, boneNames.Length);

            var chosen = EditorGUILayout.Popup(label, 0, options);
            return chosen == 0 ? currentName : boneNames[chosen - 1];
        }

        private void AddDefaultSeries(Skeleton skeleton)
        {
            var boneName = string.Empty;
            if (skeleton != null && skeleton.IsSet)
            {
                if (BoneNameConventions.TryFindContactBone(skeleton, true, out var leftIdx))
                {
                    boneName = skeleton.GetBone(leftIdx).Name;
                }
                else if (skeleton.BoneCount > 0)
                {
                    boneName = skeleton.GetBone(0).Name;
                }
            }

            _config.series.Add(new SignalPlotSeries(PlotTarget.Bone, boneName, PlotSpace.World,
                PlotQuantity.Position, PlotChannel.Y, _config.NextSeriesColor()));
            Invalidate();
        }

        private void ShowPresetsMenu(Skeleton skeleton)
        {
            var menu = new GenericMenu();

            menu.AddItem(new GUIContent("Feet / Height (World Y)"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: true, PlotSpace.World, PlotQuantity.Position, PlotChannel.Y));
            menu.AddItem(new GUIContent("Feet / World Z"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: true, PlotSpace.World, PlotQuantity.Position, PlotChannel.Z));
            menu.AddItem(new GUIContent("Feet / Stride Offset (Character Frame Z)"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: true, PlotSpace.CharacterFrame, PlotQuantity.Position, PlotChannel.Z));
            menu.AddItem(new GUIContent("Feet / Speed (World)"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: true, PlotSpace.World, PlotQuantity.Velocity, PlotChannel.Magnitude));

            menu.AddSeparator(string.Empty);

            menu.AddItem(new GUIContent("Toes / Height (World Y)"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: false, PlotSpace.World, PlotQuantity.Position, PlotChannel.Y));
            menu.AddItem(new GUIContent("Toes / World Z"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: false, PlotSpace.World, PlotQuantity.Position, PlotChannel.Z));
            menu.AddItem(new GUIContent("Toes / Speed (World)"), false,
                () => ApplyFootPairPreset(skeleton, preferFoot: false, PlotSpace.World, PlotQuantity.Velocity, PlotChannel.Magnitude));

            menu.AddSeparator(string.Empty);

            menu.AddItem(new GUIContent("Root / Yaw (deg)"), false, () =>
            {
                _config.series.Add(new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty,
                    PlotSpace.World, PlotQuantity.Rotation, PlotChannel.Yaw, _config.NextSeriesColor()));
                Invalidate();
            });
            menu.AddItem(new GUIContent("Root / Yaw Unwrapped (deg)"), false, () =>
            {
                _config.series.Add(new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty,
                    PlotSpace.World, PlotQuantity.Rotation, PlotChannel.Yaw, _config.NextSeriesColor(),
                    unwrapAngles: true));
                Invalidate();
            });
            menu.AddItem(new GUIContent("Root / Yaw Rate (deg/s)"), false, () =>
            {
                _config.series.Add(new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty,
                    PlotSpace.World, PlotQuantity.AngularVelocity, PlotChannel.Yaw, _config.NextSeriesColor()));
                Invalidate();
            });
            menu.AddItem(new GUIContent("Root / Ground Speed (m/s)"), false, () =>
            {
                _config.series.Add(new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty,
                    PlotSpace.World, PlotQuantity.Velocity, PlotChannel.Horizontal, _config.NextSeriesColor()));
                Invalidate();
            });

            menu.ShowAsContext();
        }

        private void ApplyFootPairPreset(Skeleton skeleton, bool preferFoot, PlotSpace space,
            PlotQuantity quantity, PlotChannel channel)
        {
            var leftName = FindFootOrToe(skeleton, true, preferFoot);
            var rightName = FindFootOrToe(skeleton, false, preferFoot);

            if (!string.IsNullOrEmpty(leftName))
            {
                _config.series.Add(new SignalPlotSeries(PlotTarget.Bone, leftName, space,
                    quantity, channel, _config.NextSeriesColor()));
            }

            if (!string.IsNullOrEmpty(rightName))
            {
                _config.series.Add(new SignalPlotSeries(PlotTarget.Bone, rightName, space,
                    quantity, channel, _config.NextSeriesColor()));
            }

            if (string.IsNullOrEmpty(leftName) && string.IsNullOrEmpty(rightName))
            {
                AddDefaultSeries(skeleton);
                return;
            }

            Invalidate();
        }

        private static string FindFootOrToe(Skeleton skeleton, bool left, bool preferFoot)
        {
            if (skeleton == null || !skeleton.IsSet) return string.Empty;

            if (preferFoot)
            {
                var token = left ? "LeftFoot" : "RightFoot";
                for (var i = 0; i < skeleton.BoneCount; i++)
                {
                    var name = skeleton.GetBone(i).Name;
                    if (name.IndexOf(token, StringComparison.OrdinalIgnoreCase) >= 0) return name;
                }
            }

            return BoneNameConventions.TryFindContactBone(skeleton, left, out var index)
                ? skeleton.GetBone(index).Name
                : string.Empty;
        }
    }
}
