using System;
using System.Collections.Generic;
using System.Text;
using UnityEditor;
using UnityEditor.Callbacks;
using UnityEditor.ShortcutManagement;
using UnityEditor.UIElements;
using UnityEngine;
using UnityEngine.UIElements;

namespace AnimationTools.Editor
{
    /// <summary>
    /// Views and edits an <see cref="AnnotatedAnimationClip"/>: a scrubbable preview of the motion,
    /// a zoomable timeline with one lane per clip component, and an inspector for whichever lane is
    /// focused.
    /// </summary>
    /// <remarks>
    /// A UI Toolkit shell around three <c>IMGUIContainer</c>s (preview, timeline, inspector). See
    /// <c>openwiki/animation-tools/clip-editor.md</c>.
    /// </remarks>
    public sealed class AnnotatedClipEditorWindow : EditorWindow
    {
        private const float InspectorWidth = 320f;
        private const float MinPreviewHeight = 120f;
        private const float MinPlaybackSpeed = 0.05f;
        private const float MaxPlaybackSpeed = 4f;
        private static readonly float[] SpeedPresets = { 0.1f, 0.25f, 0.5f, 0.75f, 1f, 1.5f, 2f, 4f };

        [SerializeField] private AnnotatedAnimationClip _clip;
        [SerializeField] private bool _locked;
        [SerializeField] private int _playheadClipFrame;
        [SerializeField] private float _playbackSpeed = 1f;
        [SerializeField] private ClipTimeAxis _axis;
        [SerializeField] private Vector2 _timelineScroll;
        [SerializeField] private float _headerWidth = 168f;
        [SerializeField] private int _focusedRowIndex = -1;
        [SerializeField] private bool _labelsAsSeconds;
        [SerializeField] private bool _autosave;
        [SerializeField] private List<SignalPlotConfig> _plots = new();

        // Unsaved edits parked across a domain reload, which destroys the working copy.
        [SerializeField] private string _unsavedEditsJson;

        [NonSerialized] private AnnotatedAnimationClip _workingCopy;
        [NonSerialized] private string _savedJson;
        [NonSerialized] private int _checkedDataVersion = -1;
        [NonSerialized] private ClipEditorContext _context;
        [NonSerialized] private SkeletonPreview _preview;
        [NonSerialized] private ClipTimelineView _timeline;
        [NonSerialized] private IMGUIContainer _timelinePane;
        [NonSerialized] private List<ClipTrackRow> _rows = new();
        [NonSerialized] private ClipTrackViewState _viewState;
        [NonSerialized] private string _trackSignature;
        [NonSerialized] private string _assetGuid = string.Empty;

        [NonSerialized] private bool _isPlaying;
        [NonSerialized] private double _lastUpdateTime;
        [NonSerialized] private float _playbackFrames;

        private ObjectField _clipField;
        private ToolbarButton _playButton;
        private FloatField _speedField;
        private ToolbarButton _saveButton;
        private Label _frameLabel;

        [MenuItem("MoSynth/Animation/Clip Editor...", priority = 100)]
        public static void Open() => Open(Selection.activeObject as AnnotatedAnimationClip);

        public static void Open(AnnotatedAnimationClip clip)
        {
            var window = GetWindow<AnnotatedClipEditorWindow>();
            window.titleContent = new GUIContent("Clip Editor");
            window.minSize = new Vector2(720f, 420f);

            if (clip != null) window.SetClip(clip);
            window.Focus();
        }

        [OnOpenAsset]
        private static bool OnOpenAsset(int instanceId, int line)
        {
            if (EditorUtility.InstanceIDToObject(instanceId) is not AnnotatedAnimationClip clip) return false;

            Open(clip);
            return true;
        }

        private void OnEnable()
        {
            // Not relied on: IMGUIContainers may still get no MouseMove, so TimelineModalOperator
            // samples the cursor on repaint.
            wantsMouseMove = true;

            _timeline = new ClipTimelineView();
            _preview = new SkeletonPreview();
            _preview.DrawingOverlays += DrawTrackOverlays;

            Undo.undoRedoPerformed += OnUndoRedo;
            EditorApplication.update += OnEditorUpdate;
            Selection.selectionChanged += OnSelectionChanged;

            _playbackSpeed = _playbackSpeed <= 0f ? 1f : ClampPlaybackSpeed(_playbackSpeed);
            _lastUpdateTime = EditorApplication.timeSinceStartup;
            RebuildContext();
        }

        private void OnDisable()
        {
            _context?.CancelModal();

            // A window closed mid-pan would otherwise leave the whole Editor wrapping the cursor.
            EditorGUIUtility.SetWantsMouseJumping(0);

            Undo.undoRedoPerformed -= OnUndoRedo;
            EditorApplication.update -= OnEditorUpdate;
            Selection.selectionChanged -= OnSelectionChanged;

            if (_preview != null) _preview.DrawingOverlays -= DrawTrackOverlays;
            _preview?.Dispose();
            _preview = null;

            DisposeTracks();
            SaveViewState();

            _unsavedEditsJson = hasUnsavedChanges ? EditorJsonUtility.ToJson(_workingCopy) : null;
            DestroyWorkingCopy();
        }

        public void CreateGUI()
        {
            rootVisualElement.Clear();
            rootVisualElement.style.flexDirection = FlexDirection.Column;

            rootVisualElement.Add(BuildToolbar());

            var split = new TwoPaneSplitView(1, InspectorWidth, TwoPaneSplitViewOrientation.Horizontal);
            split.style.flexGrow = 1f;

            var leftSplit = new TwoPaneSplitView(0, 260f, TwoPaneSplitViewOrientation.Vertical);
            leftSplit.style.flexGrow = 1f;

            var previewPane = new IMGUIContainer(DrawPreview);
            previewPane.style.flexGrow = 1f;
            previewPane.style.minHeight = MinPreviewHeight;

            _timelinePane = new IMGUIContainer(DrawTimeline);
            _timelinePane.style.flexGrow = 1f;
            _timelinePane.style.minHeight = 100f;

            // Keys reach a lane only if the panel has focused this container; ClipTimelineView
            // claims IMGUI keyboard focus on a lane click, and this is the other half.
            _timelinePane.focusable = true;
            _timelinePane.RegisterCallback<PointerDownEvent>(_ => _timelinePane.Focus());

            leftSplit.Add(previewPane);
            leftSplit.Add(_timelinePane);

            var inspectorScroll = new ScrollView { style = { flexGrow = 1f } };
            inspectorScroll.Add(new IMGUIContainer(DrawInspector));

            split.Add(leftSplit);
            split.Add(inspectorScroll);
            rootVisualElement.Add(split);
        }

        private VisualElement BuildToolbar()
        {
            var toolbar = new Toolbar();

            _clipField = new ObjectField
            {
                objectType = typeof(AnnotatedAnimationClip),
                allowSceneObjects = false,
                value = _clip,
                style = { width = 220f }
            };
            _clipField.RegisterValueChangedCallback(evt => SetClip(evt.newValue as AnnotatedAnimationClip));
            toolbar.Add(_clipField);

            var lockToggle = new ToolbarToggle { text = "Lock", value = _locked, tooltip = "Stop following the Project selection" };
            lockToggle.RegisterValueChangedCallback(evt => _locked = evt.newValue);
            toolbar.Add(lockToggle);

            toolbar.Add(new ToolbarButton(() => StepFrames(-1))
                { text = "|◀", tooltip = "Previous frame" });

            _playButton = new ToolbarButton(TogglePlayback) { tooltip = "Play / pause  (Space)" };
            RefreshPlayButton();
            toolbar.Add(_playButton);

            toolbar.Add(new ToolbarButton(() => StepFrames(1))
                { text = "▶|", tooltip = "Next frame" });

            _speedField = new FloatField("Playback speed")
            {
                value = _playbackSpeed,
                isDelayed = true,
                tooltip = "Playback speed multiplier (drag label or type a value)",
                style = { width = 136f, marginLeft = 6f, marginRight = 0f }
            };
            _speedField.labelElement.style.minWidth = 88f;
            _speedField.labelElement.style.width = 90f;
            _speedField.labelElement.style.paddingLeft = 0f;
            _speedField.labelElement.style.paddingRight = 4f;
            _speedField.RegisterValueChangedCallback(evt => SetPlaybackSpeed(evt.newValue));
            toolbar.Add(_speedField);

            toolbar.Add(new ToolbarMenu
            {
                text = string.Empty,
                tooltip = "Playback speed presets",
                style = { width = 18f, paddingLeft = 2f, paddingRight = 2f }
            }.WithDeferredMenu(BuildSpeedMenu));

            _frameLabel = new Label { style = { unityTextAlign = TextAnchor.MiddleLeft, minWidth = 150f, marginLeft = 6f } };
            toolbar.Add(_frameLabel);

            toolbar.Add(new ToolbarSpacer { flex = true });

            _saveButton = new ToolbarButton(SaveClip)
                { text = "Save", tooltip = "Write this clip's edits to its asset file" };
            _saveButton.SetEnabled(hasUnsavedChanges);
            toolbar.Add(_saveButton);

            var autosaveToggle = new ToolbarToggle
            {
                text = "Autosave", value = _autosave,
                tooltip = "Write the clip to its asset file after every edit"
            };
            autosaveToggle.RegisterValueChangedCallback(evt => _autosave = evt.newValue);
            toolbar.Add(autosaveToggle);

            var secondsToggle = new ToolbarToggle { text = "Seconds", value = _labelsAsSeconds };
            secondsToggle.RegisterValueChangedCallback(evt =>
            {
                _labelsAsSeconds = evt.newValue;
                Repaint();
            });
            toolbar.Add(secondsToggle);

            toolbar.Add(new ToolbarMenu { text = "Lanes" }.WithDeferredMenu(BuildLanesMenu));

            return toolbar;
        }

        private void BuildSpeedMenu(DropdownMenu menu)
        {
            foreach (var preset in SpeedPresets)
            {
                var captured = preset;
                menu.AppendAction($"{captured:0.##}×",
                    _ => SetPlaybackSpeed(captured),
                    _ => Mathf.Approximately(_playbackSpeed, captured)
                        ? DropdownMenuAction.Status.Checked
                        : DropdownMenuAction.Status.Normal);
            }
        }

        private static float ClampPlaybackSpeed(float speed)
        {
            if (float.IsNaN(speed) || float.IsInfinity(speed)) return 1f;
            return Mathf.Clamp(speed, MinPlaybackSpeed, MaxPlaybackSpeed);
        }

        private void SetPlaybackSpeed(float speed)
        {
            _playbackSpeed = ClampPlaybackSpeed(speed);
            _speedField?.SetValueWithoutNotify(_playbackSpeed);
        }

        private void BuildLanesMenu(DropdownMenu menu)
        {
            if (_rows.Count == 0)
            {
                menu.AppendAction("(no components)", _ => { }, DropdownMenuAction.Status.Disabled);
                return;
            }

            foreach (var row in _rows)
            {
                var captured = row;
                menu.AppendAction(captured.Track?.Title ?? "(missing)",
                    _ =>
                    {
                        captured.Visible = !captured.Visible;
                        SaveViewState();
                        Repaint();
                    },
                    _ => captured.Visible ? DropdownMenuAction.Status.Checked : DropdownMenuAction.Status.Normal);
            }
        }

        /// <summary>Opens the component type menu, from the button under the component list.</summary>
        private void ShowAddComponentMenu()
        {
            var menu = new GenericMenu();

            if (_context == null)
            {
                menu.AddDisabledItem(new GUIContent("(no clip)"));
                menu.ShowAsContext();
                return;
            }

            foreach (var type in AddableComponentTypes())
            {
                var captured = type;
                menu.AddItem(new GUIContent(ObjectNames.NicifyVariableName(type.Name)), false,
                    () => AddComponent(captured));
            }

            menu.AddSeparator(string.Empty);
            menu.AddItem(new GUIContent("Signal Plot (View Only)"), false, AddSignalPlot);

            menu.ShowAsContext();
        }

        /// <summary>
        /// Every component the Add menu offers. A type with no parameterless constructor cannot be
        /// created as a managed reference, so it is skipped rather than offered and then failing.
        /// </summary>
        private static IEnumerable<Type> AddableComponentTypes()
        {
            foreach (var type in TypeCache.GetTypesDerivedFrom<AnimationClipComponent>())
            {
                if (type.IsAbstract || type.GetConstructor(Type.EmptyTypes) == null) continue;

                yield return type;
            }
        }

        private void AddComponent(Type componentType)
        {
            var components = _context.ComponentsProperty;
            components.arraySize++;

            var element = components.GetArrayElementAtIndex(components.arraySize - 1);
            element.managedReferenceValue = Activator.CreateInstance(componentType);

            Undo.SetCurrentGroupName($"Add {componentType.Name}");
            _context.Commit();

            RebuildTracks();
            _focusedRowIndex = _rows.Count - 1;

            // Lane visibility is remembered per component type, so a just-added component could
            // otherwise come back hidden.
            if (_focusedRowIndex >= 0)
            {
                _rows[_focusedRowIndex].Visible = true;
                SaveViewState();
            }

            Repaint();
        }

        private void RemoveFocusedComponent()
        {
            if (_context == null || _focusedRowIndex < 0 || _focusedRowIndex >= _rows.Count) return;

            var row = _rows[_focusedRowIndex];
            if (row.IsPlot)
            {
                RemoveSignalPlot(row.PlotIndex);
                return;
            }

            var componentIndex = row.ComponentIndex;
            _context.ComponentsProperty.DeleteArrayElementAtIndex(componentIndex);

            Undo.SetCurrentGroupName("Remove clip component");
            _context.Commit();

            RebuildTracks();
            _focusedRowIndex = Mathf.Min(_focusedRowIndex, _rows.Count - 1);
            Repaint();
        }

        private void AddSignalPlot()
        {
            _plots ??= new List<SignalPlotConfig>();
            _plots.Add(new SignalPlotConfig());

            RebuildTracks();
            _focusedRowIndex = _rows.Count - 1;
            Repaint();
        }

        private void RemoveSignalPlot(int plotIndex)
        {
            if (_plots == null || plotIndex < 0 || plotIndex >= _plots.Count) return;

            _plots.RemoveAt(plotIndex);
            RebuildTracks();
            _focusedRowIndex = Mathf.Min(_focusedRowIndex, _rows.Count - 1);
            Repaint();
        }

        private void SetClip(AnnotatedAnimationClip clip)
        {
            if (_clip == clip) return;

            if (!ConfirmLeavingClip())
            {
                _clipField?.SetValueWithoutNotify(_clip);
                return;
            }

            SaveViewState();

            _clip = clip;
            _unsavedEditsJson = null;
            if (_clipField != null && _clipField.value != clip) _clipField.value = clip;

            _focusedRowIndex = -1;
            _timelineScroll = Vector2.zero;
            _axis = default;
            _playheadClipFrame = 0;

            RebuildContext();
            Repaint();
        }

        private void OnSelectionChanged()
        {
            // With edits pending, following the selection would prompt on every Project click.
            if (_locked || hasUnsavedChanges) return;
            if (Selection.activeObject is not AnnotatedAnimationClip clip) return;

            SetClip(clip);
        }

        private void RebuildContext()
        {
            DisposeTracks();
            DestroyWorkingCopy();

            _context = null;
            _trackSignature = null;
            _assetGuid = string.Empty;

            if (_clip == null)
            {
                RefreshUnsavedState();
                return;
            }

            _assetGuid = AssetDatabase.AssetPathToGUID(AssetDatabase.GetAssetPath(_clip));
            _viewState = ClipTrackViewState.Load(_assetGuid);

            _workingCopy = CreateWorkingCopy(_clip);
            _savedJson = EditorJsonUtility.ToJson(_workingCopy);

            if (!string.IsNullOrEmpty(_unsavedEditsJson))
            {
                EditorJsonUtility.FromJsonOverwrite(_unsavedEditsJson, _workingCopy);
                _unsavedEditsJson = null;
            }

            _context = new ClipEditorContext(_workingCopy, Repaint);
            _context.SeekToClipFrame(_playheadClipFrame);
            _checkedDataVersion = _context.DataVersion;

            RebuildTracks();
            RefreshUnsavedState();
        }

        /// <summary>
        /// The in-memory copy the window edits, so the asset file changes only on save.
        /// </summary>
        private static AnnotatedAnimationClip CreateWorkingCopy(AnnotatedAnimationClip asset)
        {
            var copy = Instantiate(asset);
            copy.name = asset.name;
            copy.hideFlags = HideFlags.DontSave;
            return copy;
        }

        private void DestroyWorkingCopy()
        {
            if (_workingCopy == null) return;

            Undo.ClearUndo(_workingCopy);
            DestroyImmediate(_workingCopy);
            _workingCopy = null;
        }

        private void SaveClip()
        {
            if (_workingCopy == null) return;

            if (_clip == null)
            {
                Debug.LogError($"[Clip Editor] {_workingCopy.name}: the asset no longer exists, so there is nothing to save to.");
                return;
            }

            _context.Commit();

            // CopySerialized carries hide flags over too, and the copy's DontSave must not reach the asset.
            var assetHideFlags = _clip.hideFlags;
            EditorUtility.CopySerialized(_workingCopy, _clip);
            _clip.hideFlags = assetHideFlags;

            EditorUtility.SetDirty(_clip);
            AssetDatabase.SaveAssetIfDirty(_clip);

            _savedJson = EditorJsonUtility.ToJson(_workingCopy);
            RefreshUnsavedState();
        }

        /// <summary>Called by Unity when the window closes with unsaved changes and the user picks Save.</summary>
        public override void SaveChanges()
        {
            SaveClip();
            base.SaveChanges();
        }

        /// <summary>
        /// Asks what to do with unsaved edits before the window drops them. Returns false to stay on
        /// the current clip.
        /// </summary>
        private bool ConfirmLeavingClip()
        {
            if (!hasUnsavedChanges) return true;

            var choice = EditorUtility.DisplayDialogComplex("Unsaved clip changes",
                $"Save the changes to {_workingCopy.name}?", "Save", "Cancel", "Discard");

            switch (choice)
            {
                case 0:
                    SaveClip();
                    return true;
                case 2:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        /// Compares the working copy with what was last loaded or saved, so undoing back to the
        /// saved state clears the flag again.
        /// </summary>
        private void RefreshUnsavedState()
        {
            var unsaved = _workingCopy != null && EditorJsonUtility.ToJson(_workingCopy) != _savedJson;

            // Read by Unity's close prompt; setting hasUnsavedChanges also puts the asterisk on the tab.
            saveChangesMessage = unsaved ? $"Save the changes to {_workingCopy.name}?" : string.Empty;
            hasUnsavedChanges = unsaved;

            _saveButton?.SetEnabled(unsaved);
        }

        /// <summary>
        /// Re-checks for unsaved edits after the clip's data moved, and autosaves. Polled rather than
        /// hooked into each commit, because undo and some track edits bypass
        /// <see cref="ClipEditorContext.Commit"/>; all of them bump the data version.
        /// </summary>
        private void PollUnsavedState()
        {
            // The asset was deleted under the window: there is nothing left to save the edits to.
            if (_clip == null && _workingCopy != null)
            {
                RebuildContext();
                Repaint();
                return;
            }

            if (_context == null || _context.DataVersion == _checkedDataVersion) return;

            // A drag or grab applies its edit as it goes; wait until the interaction ends.
            if (GUIUtility.hotControl != 0 || _context.Modal.IsActive) return;

            _checkedDataVersion = _context.DataVersion;
            RefreshUnsavedState();

            if (_autosave && hasUnsavedChanges) SaveClip();
        }

        /// <summary>
        /// Rebuilds the row list when the components list has changed shape. Cheap to call every
        /// repaint: the signature comparison is what decides whether anything is actually rebuilt.
        /// </summary>
        private void RebuildTracksIfStale()
        {
            if (_context == null) return;

            var signature = BuildTrackSignature();
            if (signature == _trackSignature) return;

            RebuildTracks();
        }

        private string BuildTrackSignature()
        {
            var builder = new StringBuilder();
            foreach (var component in _context.Clip.components)
            {
                builder.Append(component?.GetType().FullName ?? "null").Append('|');
            }

            return builder.ToString();
        }

        private void RebuildTracks()
        {
            DisposeTracks();

            _rows = new List<ClipTrackRow>();
            if (_context == null) return;

            _trackSignature = BuildTrackSignature();

            var components = _context.Clip.components;
            for (var i = 0; i < components.Count; i++)
            {
                var component = components[i];
                if (component == null) continue;

                var track = ClipComponentTrackRegistry.Create(component);
                track.Editor = _context;
                track.Component = component;

                var row = new ClipTrackRow
                {
                    Track = track,
                    ComponentIndex = i,
                    LaneHeight = track.DefaultLaneHeight
                };

                _viewState?.Apply(row);
                _rows.Add(row);

                track.OnEnable();
            }

            _plots ??= new List<SignalPlotConfig>();
            for (var p = 0; p < _plots.Count; p++)
            {
                var plot = _plots[p];
                if (plot == null) continue;

                var track = new SignalPlotTrack(plot) { Editor = _context };
                var row = new ClipTrackRow
                {
                    Track = track,
                    ComponentIndex = -1,
                    PlotIndex = p,
                    LaneHeight = plot.laneHeight > 0f ? plot.laneHeight : track.DefaultLaneHeight,
                    HeightIsUserSet = plot.heightIsUserSet,
                    Visible = plot.visible
                };
                _rows.Add(row);

                track.OnEnable();
            }

            RefreshTrackProperties();
        }

        /// <summary>
        /// Re-resolves each track's array element. Array-element properties are invalidated by any
        /// insertion, deletion or <c>Update()</c>, so they are resolved per repaint, never cached.
        /// </summary>
        private void RefreshTrackProperties()
        {
            if (_context == null) return;

            var components = _context.ComponentsProperty;
            if (components == null) return;

            foreach (var row in _rows)
            {
                if (row.IsPlot) continue;

                row.Track.ComponentProperty = row.ComponentIndex < components.arraySize
                    ? components.GetArrayElementAtIndex(row.ComponentIndex)
                    : null;
            }
        }

        private void DisposeTracks()
        {
            if (_rows == null) return;

            foreach (var row in _rows)
            {
                row.Track?.OnDisable();
            }

            _rows.Clear();
        }

        private void SaveViewState()
        {
            if (_rows == null) return;

            foreach (var row in _rows)
            {
                if (row.IsPlot && _plots != null && row.PlotIndex < _plots.Count && _plots[row.PlotIndex] != null)
                {
                    var plot = _plots[row.PlotIndex];
                    plot.laneHeight = row.LaneHeight;
                    plot.heightIsUserSet = row.HeightIsUserSet;
                    plot.visible = row.Visible;
                }
                else
                {
                    _viewState?.Record(row);
                }
            }

            if (_viewState != null && !string.IsNullOrEmpty(_assetGuid))
            {
                _viewState.Save(_assetGuid);
            }
        }

        /// <summary>
        /// Reloads every open editor whose clip asset changed, asking first where that would drop
        /// unsaved edits.
        /// </summary>
        /// <remarks>
        /// Call after writing to a clip asset from outside the editor; the windows edit working
        /// copies, so nothing else tells them the asset moved.
        /// </remarks>
        public static void RefreshOpenWindows()
        {
            foreach (var window in Resources.FindObjectsOfTypeAll<AnnotatedClipEditorWindow>())
            {
                window.ReloadIfAssetChanged();
            }
        }

        private void ReloadIfAssetChanged()
        {
            if (_clip == null || _workingCopy == null) return;

            // Snapshotted through a fresh copy so name and hide flags match what _savedJson was taken from.
            var assetCopy = CreateWorkingCopy(_clip);
            var assetJson = EditorJsonUtility.ToJson(assetCopy);
            DestroyImmediate(assetCopy);

            if (assetJson == _savedJson) return;

            if (hasUnsavedChanges && !EditorUtility.DisplayDialog("Clip changed outside the editor",
                    $"{_clip.name} was modified outside the Clip Editor. Reload it and discard your unsaved changes?",
                    "Reload", "Keep My Changes"))
            {
                return;
            }

            RebuildContext();
            Repaint();
        }

        private void OnUndoRedo()
        {
            if (_context == null) return;

            _context.RefreshFromAsset();
            RebuildTracks();
            Repaint();
        }

        private void OnEditorUpdate()
        {
            var now = EditorApplication.timeSinceStartup;
            var deltaTime = (float)(now - _lastUpdateTime);
            _lastUpdateTime = now;

            PollUnsavedState();

            if (!_isPlaying || _context == null || !_context.IsValid) return;

            // Playback loops the slice rather than the clip: the slice is the part that is kept.
            var sliceFrames = _context.SliceFrameCount;
            if (sliceFrames <= 1 || _context.FrameTime <= 0f) return;

            _playbackFrames += deltaTime * _playbackSpeed / _context.FrameTime;
            var steps = Mathf.FloorToInt(_playbackFrames);
            if (steps <= 0) return;

            _playbackFrames -= steps;

            // Advanced from the playhead, so scrubbing while playing relocates playback. The fold
            // matters: the playhead can sit outside the slice, since seeking clamps to the clip.
            var sliceFrame = _context.ClipToSliceFrame(_context.PlayheadClipFrame) + steps;
            sliceFrame = (sliceFrame % sliceFrames + sliceFrames) % sliceFrames;

            _context.SeekToClipFrame(_context.SliceToClipFrame(sliceFrame));
            Repaint();
        }

        /// <summary>
        /// Space, from anywhere in the window. A shortcut-manager binding rather than a key event,
        /// because each pane has its own IMGUI focus; it also stays out of text fields and is
        /// rebindable.
        /// </summary>
        [Shortcut("MoSynth/Clip Editor/Play or Pause", typeof(AnnotatedClipEditorWindow), KeyCode.Space)]
        private static void TogglePlaybackShortcut(ShortcutArguments args)
        {
            if (args.context is AnnotatedClipEditorWindow window) window.TogglePlayback();
        }

        private void TogglePlayback()
        {
            _isPlaying = !_isPlaying;
            RefreshPlayButton();
            Repaint();

            if (!_isPlaying) return;

            _playbackFrames = 0f;
            _lastUpdateTime = EditorApplication.timeSinceStartup;
        }

        /// <summary>Keeps the toolbar button showing what Space will do next.</summary>
        private void RefreshPlayButton()
        {
            if (_playButton != null) _playButton.text = _isPlaying ? "❚❚" : "▶";
        }

        private void StepFrames(int delta)
        {
            if (_context == null) return;

            _isPlaying = false;
            RefreshPlayButton();
            _context.SeekToClipFrame(_context.PlayheadClipFrame + delta);
            Repaint();
        }

        private void DrawPreview()
        {
            var rect = GUILayoutUtility.GetRect(10f, 10000f, 10f, 10000f);

            if (_context == null || !_context.IsValid)
            {
                GUI.Label(rect, "Select an annotated clip.", EditorStyles.centeredGreyMiniLabel);
                return;
            }

            _preview.Source = _context.Clip;
            _preview.Frame = _context.PlayheadClipFrame;
            _preview.Draw(rect, GUIStyle.none);
        }

        private void DrawTrackOverlays(SkeletonPreviewFrame frame)
        {
            if (_context == null || _rows == null) return;

            var context = new TrackOverlayContext(frame, _context);
            foreach (var row in _rows)
            {
                if (!row.Visible || row.Track == null || !row.Track.DrawsPreviewOverlay) continue;
                row.Track.DrawPreviewOverlay(context);
            }
        }

        private void DrawTimeline()
        {
            if (_context == null || !_context.IsValid)
            {
                RebuildIfClipReappeared();
                return;
            }

            RebuildTracksIfStale();
            _context.SerializedClip.Update();
            RefreshTrackProperties();

            _timeline.Axis = _axis;
            _timeline.Scroll = _timelineScroll;
            _timeline.HeaderWidth = _headerWidth;
            _timeline.FocusedRowIndex = _focusedRowIndex;
            _timeline.LabelsAsSeconds = _labelsAsSeconds;

            var rect = GUILayoutUtility.GetRect(10f, 10000f, 10f, 10000f);
            _timeline.Draw(rect, _context, _rows, ShowAddComponentMenu);

            _axis = _timeline.Axis;
            _timelineScroll = _timeline.Scroll;
            _headerWidth = _timeline.HeaderWidth;
            _focusedRowIndex = _timeline.FocusedRowIndex;
            _playheadClipFrame = _context.PlayheadClipFrame;

            if (_timeline.ViewStateChanged) SaveViewState();

            // A running mode samples the cursor on repaint, so repaints must keep coming.
            if (_context.Modal.IsActive) Repaint();

            if (_frameLabel != null)
            {
                _frameLabel.text = $"frame {_context.PlayheadClipFrame} / {_context.ClipFrameCount - 1}" +
                                   $"   slice {_context.StartFrame}-{_context.EndFrame}";
            }
        }

        private void RebuildIfClipReappeared()
        {
            if (_clip == null) return;
            if (_context != null && _context.IsValid) return;

            RebuildContext();
        }

        private void DrawInspector()
        {
            if (_context == null || !_context.IsValid)
            {
                EditorGUILayout.HelpBox("Select an AnnotatedAnimationClip to edit.", MessageType.Info);
                return;
            }

            _context.SerializedClip.Update();
            RefreshTrackProperties();

            EditorGUILayout.LabelField("Clip", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(_context.SerializedClip.FindProperty("clip"));
            EditorGUILayout.PropertyField(_context.SerializedClip.FindProperty("skeleton"));
            EditorGUILayout.PropertyField(_context.SerializedClip.FindProperty("rootMotionBone"));
            AnnotatedAnimationClipEditor.DrawFrameRange(_context.StartFrameProperty,
                _context.EndFrameProperty, _context.Clip);

            // Error, not Warning: a TryValidate failure means the asset cannot be baked at all.
            if (!((SkeletonAnimation)_context.Clip).TryValidate(out var error))
            {
                EditorGUILayout.HelpBox(error, MessageType.Error);
            }

            using (new EditorGUI.DisabledScope(true))
            {
                EditorGUILayout.LabelField(
                    $"Clip frames: {_context.ClipFrameCount}   Slice: {_context.SliceFrameCount}   " +
                    $"Frame time: {_context.FrameTime:F4}s", EditorStyles.miniLabel);
            }

            DrawSeparator();
            DrawFocusedTrackInspector();

            _context.Commit();
        }

        /// <summary>A rule between the clip's own fields and the focused component's.</summary>
        private static void DrawSeparator()
        {
            EditorGUILayout.Space(6f);

            var rule = GUILayoutUtility.GetRect(1f, 1f, GUILayout.ExpandWidth(true));
            EditorGUI.DrawRect(rule, new Color(0.12f, 0.12f, 0.13f, 1f));

            EditorGUILayout.Space(6f);
        }

        private void DrawFocusedTrackInspector()
        {
            if (_focusedRowIndex < 0 || _focusedRowIndex >= _rows.Count)
            {
                EditorGUILayout.HelpBox("Select a track in the timeline to edit it.", MessageType.None);
                return;
            }

            var row = _rows[_focusedRowIndex];
            if (row.Track == null) return;
            if (!row.IsPlot && row.Track.ComponentProperty == null) return;

            using (new EditorGUILayout.HorizontalScope())
            {
                EditorGUILayout.LabelField(row.Track.Title, EditorStyles.boldLabel);
                if (GUILayout.Button("Remove", EditorStyles.miniButton, GUILayout.Width(64f)))
                {
                    RemoveFocusedComponent();
                    return;
                }
            }

            row.Track.DrawInspector(new TrackInspectorContext(_context, row.Track.ComponentProperty, _preview));
        }
    }

    /// <summary>Lets a toolbar menu build its items each time it opens rather than once at startup.</summary>
    internal static class ToolbarMenuExtensions
    {
        public static ToolbarMenu WithDeferredMenu(this ToolbarMenu toolbarMenu, Action<DropdownMenu> build)
        {
            toolbarMenu.RegisterCallback<PointerDownEvent>(_ =>
            {
                toolbarMenu.menu.ClearItems();
                build(toolbarMenu.menu);
            }, TrickleDown.TrickleDown);

            return toolbarMenu;
        }
    }
}
