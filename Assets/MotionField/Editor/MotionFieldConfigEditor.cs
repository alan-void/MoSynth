using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AnimationTools;
using AnimationTools.Editor;
using Python.Runtime;
using UnityEditor;
using UnityEngine;
using SkeletonBone = AnimationTools.SkeletonBone;

namespace MotionField.Editor
{
/// <summary>
/// Inspector for <see cref="MotionFieldConfig"/>: extract the pose database, then train the value
/// function over it. Training runs in-process through PythonNET, synchronously on the main thread.
/// </summary>
[CustomEditor(typeof(MotionFieldConfig))]
public class MotionFieldConfigEditor : UnityEditor.Editor
{
    private UnityEngine.Object _importSource;
    private bool _showImport;
    private bool _showBoneWeights = true;

    // Cached because OnInspectorGUI repaints constantly; dropped on enable and on regeneration.
    private Skeleton _skeleton;
    private int[] _jointDepths;
    private bool _skeletonRead;

    private SerializedProperty _contactBonesProperty;

    private void OnEnable()
    {
        InvalidateSkeleton();
        _contactBonesProperty = serializedObject.FindProperty("contactBones");
    }

    private void InvalidateSkeleton()
    {
        _skeleton = null;
        _jointDepths = null;
        _skeletonRead = false;
    }

    public override void OnInspectorGUI()
    {
        var config = (MotionFieldConfig)target;

        serializedObject.Update();

        // Scoped to the fields: GUI.changed is also set by a button press, so a blanket check would
        // wipe hasTrained the instant Train Motion Field set it.
        EditorGUI.BeginChangeCheck();
        DrawPropertiesExcluding(serializedObject, "m_Script", "contactBones");
        PoseSetSourceGUI.DrawContactBones(_contactBonesProperty, config.Skeleton);
        var fieldsChanged = EditorGUI.EndChangeCheck();

        serializedObject.ApplyModifiedProperties();

        if (fieldsChanged)
        {
            // Which field moved is not knowable here, so every edit invalidates both artefacts.
            MarkStale(config, database: true);
        }

        PoseSetSourceGUI.DrawSkeletonValidation(config);

        EditorGUILayout.Space();
        DrawImportSection(config);

        EditorGUILayout.Space();
        DrawDatabaseSection(config);

        EditorGUILayout.Space();
        DrawBoneWeightSection(config);

        EditorGUILayout.Space();
        DrawTrainingSection(config);

        EditorGUILayout.Space();
        DrawVisualizationSection(config);

        if (GUI.changed)
        {
            EditorUtility.SetDirty(config);
        }
    }

    // --- Build state ----------------------------------------------------------------------------

    /// <summary>
    /// Note that an artifact no longer matches the config. <paramref name="database"/> extends that
    /// to the pose database, which drags the value function with it: extraction renumbers every
    /// state, and the value function is indexed by state.
    /// </summary>
    private static void MarkStale(MotionFieldConfig config, bool database)
    {
        if (database) config.hasPoseDatabase = false;
        config.hasTrained = false;
        EditorUtility.SetDirty(config);
    }

    private void DrawImportSection(MotionFieldConfig config)
    {
        _showImport = EditorGUILayout.Foldout(_showImport, "Import Settings From an IPoseSetSource asset", true);
        if (!_showImport) return;

        EditorGUILayout.HelpBox(
            "One-time copy of the contact threshold and contact bones from any other pose-set source " +
            "asset (e.g. a MotionMatchingData). It does not create a link -- later edits to the " +
            "source asset will not follow.",
            MessageType.Info);

        _importSource = EditorGUILayout.ObjectField(
            "Source", _importSource, typeof(UnityEngine.Object), false);

        var source = _importSource as IPoseSetSource;
        if (_importSource != null && source == null)
        {
            EditorGUILayout.HelpBox(
                $"'{_importSource.name}' does not implement IPoseSetSource.", MessageType.Warning);
        }

        using (new EditorGUI.DisabledScope(source == null))
        {
            if (GUILayout.Button("Copy Settings"))
            {
                var rigRoot = PoseSetSourceGUI.GetRigRoot(config.Skeleton);
                Undo.RecordObject(config, "Import MotionField settings");
                config.contactVelocityThreshold = source.ContactVelocityThreshold;
                config.contactBones = new List<SkeletonBone>();
                foreach (var boneName in source.ContactBoneNames)
                {
                    var bone = ResolveContactBone(boneName, rigRoot);
                    if (bone.IsSet) config.contactBones.Add(bone);
                }

                serializedObject.Update(); // the drawn list caches the old one
                MarkStale(config, database: true); // rewrites the clips extraction reads
                Debug.Log($"[MotionField] Copied contact threshold and contact bones from '{source.name}'.");
            }
        }
    }

    /// <summary>
    /// Resolves a bone name copied from another asset against this config's rig, since a
    /// <see cref="SkeletonBone"/> holds a Transform. Returns an unset bone when there is no match.
    /// </summary>
    private static SkeletonBone ResolveContactBone(string boneName, Transform rigRoot)
    {
        if (string.IsNullOrEmpty(boneName) || rigRoot == null) return new SkeletonBone();

        foreach (var transform in Skeleton.CollectTransformsDfs(rigRoot))
        {
            if (transform.name == boneName) return new SkeletonBone(new Skeleton(rigRoot), transform);
        }

        Debug.LogWarning($"[MotionField] Could not find bone \"{boneName}\" under rig \"{rigRoot.name}\" to copy.");
        return new SkeletonBone();
    }

    private void DrawDatabaseSection(MotionFieldConfig config)
    {
        EditorGUILayout.LabelField("Pose Database", EditorStyles.boldLabel);
        EditorGUILayout.LabelField("Output", ProjectRelative(config.GetAssetPath()));

        if (File.Exists(config.GetPoseDatabasePath()))
        {
            DrawBuildState(config.hasPoseDatabase,
                "The config changed since the pose database was generated. Regenerate it, then " +
                "retrain -- extraction renumbers every state, which invalidates the value function " +
                "too.");
        }

        // DrawSkeletonValidation has already shown why; the clips are checked when the button is pressed.
        using (new EditorGUI.DisabledScope(!PoseSetImporter.TryValidateSettings(config, out _)))
        {
            if (GUILayout.Button("Generate Pose Database", GUILayout.Height(24)))
            {
                GeneratePoseDatabase(config);
                InvalidateSkeleton(); // the joint list the bone weight rows are drawn from
            }
        }
    }

    /// <summary>Say which button needs pressing, or confirm that none does.</summary>
    private static void DrawBuildState(bool current, string staleMessage)
    {
        if (current)
        {
            EditorGUILayout.LabelField(" ", "Up to date with this config.", EditorStyles.miniLabel);
            return;
        }

        EditorGUILayout.HelpBox(staleMessage, MessageType.Error);
    }

    /// <summary>
    /// Per-joint weights, drawn as the skeleton hierarchy with a row for every joint.
    /// </summary>
    private void DrawBoneWeightSection(MotionFieldConfig config)
    {
        _showBoneWeights = EditorGUILayout.Foldout(
            _showBoneWeights, "Bone Weights (similarity metric)", true);
        if (!_showBoneWeights) return;

        if (!TryReadSkeleton(config))
        {
            EditorGUILayout.HelpBox(
                "Assign this config's skeleton first — it is the bone list the similarity metric " +
                "is computed over.",
                MessageType.Warning);
            return;
        }

        EditorGUILayout.HelpBox(
            "Multiplies each joint's contribution to the k-NN distance, on top of the global " +
            "Pos Weight and Vel Weight. The metric sums over joints, so lowering one stops it " +
            "outvoting the joints you care about; 0 removes it from matching entirely.\n" +
            "This changes the metric, so retrain the value function afterwards -- until then " +
            "the stage rejects the stale one and falls back to greedy control.",
            MessageType.None);

        DrawBoneWeightRows(config);
        DrawBoneWeightFooter(config);
    }

    private void DrawBoneWeightRows(MotionFieldConfig config)
    {
        const float fieldWidth = 54f;

        using (new EditorGUILayout.HorizontalScope())
        {
            EditorGUILayout.LabelField("Joint", EditorStyles.miniBoldLabel);
            EditorGUILayout.LabelField("Pos", EditorStyles.miniBoldLabel, GUILayout.Width(fieldWidth));
            EditorGUILayout.LabelField("Vel", EditorStyles.miniBoldLabel, GUILayout.Width(fieldWidth));
        }

        for (var i = 0; i < _skeleton.BoneCount; i++)
        {
            var bone = _skeleton.GetBone(i);
            var weight = config.GetBoneWeight(bone.Name);

            using (new EditorGUILayout.HorizontalScope())
            {
                GUILayout.Space(_jointDepths[i] * 12f);

                EditorGUILayout.LabelField(new GUIContent(bone.Name, $"joint {i}"),
                    weight.IsNeutral ? EditorStyles.label : EditorStyles.boldLabel);

                var position = EditorGUILayout.FloatField(
                    weight.position, GUILayout.Width(fieldWidth));
                var velocity = EditorGUILayout.FloatField(
                    weight.velocity, GUILayout.Width(fieldWidth));

                if (Mathf.Approximately(position, weight.position) &&
                    Mathf.Approximately(velocity, weight.velocity)) continue;

                Undo.RecordObject(config, "Edit bone weight");
                config.SetBoneWeight(new MotionFieldConfig.BoneWeight(
                    bone.Name, Mathf.Max(0f, position), Mathf.Max(0f, velocity)));
                // The metric changes, the extraction does not, so only the training is stale.
                MarkStale(config, database: false);
            }
        }
    }

    private void DrawBoneWeightFooter(MotionFieldConfig config)
    {
        var weighted = config.boneWeights
            .Where(w => !w.IsNeutral)
            .Select(w => $"{w.name} ({w.position:0.##}/{w.velocity:0.##})")
            .ToArray();

        EditorGUILayout.LabelField(
            weighted.Length == 0 ? "All joints at 1 -- metric unchanged." : string.Join(", ", weighted),
            EditorStyles.wordWrappedMiniLabel);

        using (new EditorGUILayout.HorizontalScope())
        {
            using (new EditorGUI.DisabledScope(weighted.Length == 0))
            {
                if (GUILayout.Button("Reset All To 1"))
                {
                    Undo.RecordObject(config, "Reset bone weights");
                    config.boneWeights.Clear();
                    MarkStale(config, database: false);
                }
            }

            if (GUILayout.Button("Reload Skeleton"))
            {
                InvalidateSkeleton();
            }
        }

        // Python ignores names the skeleton lacks, but keeping them would make the summary lie.
        var orphans = config.boneWeights
            .Where(w => !_skeleton.TryFindByName(w.name, out _))
            .ToList();
        if (orphans.Count == 0) return;

        EditorGUILayout.HelpBox(
            $"{orphans.Count} weight(s) name joints this skeleton does not have and are ignored: " +
            string.Join(", ", orphans.Select(w => w.name)), MessageType.Warning);

        if (GUILayout.Button("Remove Stale Entries"))
        {
            Undo.RecordObject(config, "Remove stale bone weights");
            config.boneWeights.RemoveAll(w => !_skeleton.TryFindByName(w.name, out _));
            MarkStale(config, database: false);
        }
    }

    /// <summary>Read and cache the database skeleton, with each joint's depth for indentation.</summary>
    private bool TryReadSkeleton(MotionFieldConfig config)
    {
        if (_skeletonRead) return _skeleton != null;
        _skeletonRead = true;

        if (!config.TryGetDatabaseSkeleton(out var skeleton) || skeleton.BoneCount == 0)
        {
            return false;
        }

        _skeleton = skeleton;
        _jointDepths = new int[skeleton.BoneCount];

        for (var i = 0; i < skeleton.BoneCount; i++)
        {
            var depth = 0;
            var parent = skeleton.GetParentIndex(i);
            // Bounded by the joint count so a cyclic parent index cannot hang the inspector.
            while (parent >= 0 && parent < skeleton.BoneCount && depth < skeleton.BoneCount)
            {
                depth++;
                parent = skeleton.GetParentIndex(parent);
            }

            _jointDepths[i] = depth;
        }

        return true;
    }

    private void DrawTrainingSection(MotionFieldConfig config)
    {
        EditorGUILayout.LabelField("Value Function", EditorStyles.boldLabel);

        var databaseExists = File.Exists(config.GetPoseDatabasePath());
        var seedsValid = config.TryValidateTrainingSeeds(out var seedError);
        var anyTrained = false;
        var shownSeeds = new HashSet<int>();

        if (config.trainingSeeds != null)
        {
            foreach (var trainingSeed in config.trainingSeeds)
            {
                if (!shownSeeds.Add(trainingSeed)) continue;
                var label = trainingSeed == config.seed
                    ? $"Seed {trainingSeed} (default)"
                    : $"Seed {trainingSeed}";
                anyTrained |= DrawSeedFileStatus(label, config.GetValueFunctionPath(trainingSeed));
            }
        }

        if (shownSeeds.Add(config.seed))
        {
            anyTrained |= DrawSeedFileStatus($"Default seed {config.seed}", config.GetValueFunctionPath());
        }

        if (!seedsValid)
        {
            EditorGUILayout.HelpBox(seedError, MessageType.Error);
        }

        if (!databaseExists)
        {
            EditorGUILayout.HelpBox("Generate the pose database first.", MessageType.Warning);
        }
        else if (anyTrained)
        {
            DrawBuildState(config.hasTrained,
                "The config changed since the value function was trained. Until it is retrained " +
                "the stage rejects it and runs the one-step-greedy policy.");
        }

        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorGUILayout.HelpBox(
                "Training is disabled in play mode. It would hold the Python GIL for seconds at a " +
                "time and stall the running MotionFieldStage.", MessageType.Info);
        }

        var blocked = !databaseExists || EditorApplication.isPlayingOrWillChangePlaymode;
        var multiSeed = config.trainingSeeds != null && config.trainingSeeds.Count > 1;
        var singleNonDefault = config.trainingSeeds != null && config.trainingSeeds.Count == 1 &&
                               config.trainingSeeds[0] != config.seed;

        using (new EditorGUI.DisabledScope(blocked || !seedsValid))
        {
            var buttonLabel = multiSeed
                ? $"Train All Seeds ({string.Join(", ", config.trainingSeeds)})"
                : config.trainingSeeds != null && config.trainingSeeds.Count == 1
                    ? $"Train Motion Field (seed {config.trainingSeeds[0]})"
                    : "Train All Seeds";
            if (GUILayout.Button(buttonLabel, GUILayout.Height(30)))
            {
                TrainMotionField(config, config.trainingSeeds);
            }
        }

        if (multiSeed || singleNonDefault || !seedsValid)
        {
            using (new EditorGUI.DisabledScope(blocked))
            {
                if (GUILayout.Button($"Train Default Seed Only (seed {config.seed})", GUILayout.Height(22)))
                {
                    TrainMotionField(config, config.seed);
                }
            }
        }
    }

    private static bool DrawSeedFileStatus(string label, string valuePath)
    {
        var trained = File.Exists(valuePath);
        EditorGUILayout.LabelField(label,
            trained
                ? $"{ProjectRelative(valuePath)}  ({new FileInfo(valuePath).Length / 1024} KB)"
                : "not trained yet");
        return trained;
    }

    private void DrawVisualizationSection(MotionFieldConfig config)
    {
        EditorGUILayout.LabelField("Debug Visualization", EditorStyles.boldLabel);

        var embeddingPath = config.GetEmbeddingPath();
        var databaseExists = File.Exists(config.GetPoseDatabasePath());
        var embedded = File.Exists(embeddingPath);

        EditorGUILayout.LabelField("Embedding",
            embedded
                ? $"{ProjectRelative(embeddingPath)}  ({new FileInfo(embeddingPath).Length / 1024} KB)"
                : "not computed yet");

        if (!databaseExists)
        {
            EditorGUILayout.HelpBox("Generate the pose database first.", MessageType.Warning);
        }

        EditorGUILayout.HelpBox(
            "Projects the motion field to 3D so MotionFieldVisualizer can draw it. Independent of " +
            "training -- the value function does not need it, and deleting it only turns the " +
            "visualizer off. Expect ~20 s: the first UMAP import pays a one-off numba warm-up.\n\n" +
            "Recompute after changing any of the settings above. An embedding written by an older " +
            "version of this tool is rejected outright rather than reused, so the visualizer will " +
            "draw nothing until it is rebuilt.",
            MessageType.None);

        using (new EditorGUI.DisabledScope(!databaseExists || EditorApplication.isPlayingOrWillChangePlaymode))
        {
            if (GUILayout.Button("Compute UMAP Embedding", GUILayout.Height(30)))
            {
                ComputeEmbedding(config);
            }
        }
    }

    /// <summary>
    /// Extract and serialize the pose database, and mark any trained value function stale. Returns
    /// false if it did not get written.
    /// </summary>
    public static bool GeneratePoseDatabase(MotionFieldConfig config)
    {
        if (!config.TryValidate(out var error))
        {
            Debug.LogError($"[MotionField] '{config.name}': {error}", config);
            return false;
        }

        try
        {
            EditorUtility.DisplayProgressBar("Motion Field", "Extracting poses...", 0.3f);
            config.ImportPoseSet();

            EditorUtility.DisplayProgressBar("Motion Field", "Writing database...", 0.7f);
            new PoseSerializer().Serialize(config.GetOrImportPoseSet(), config.GetAssetPath(), config.name);

            Debug.Log($"[MotionField] Wrote {config.GetOrImportPoseSet().NumberPoses} poses to " +
                      $"{ProjectRelative(config.GetAssetPath())}.");

            config.hasPoseDatabase = true;
            config.hasTrained = false; // the states the value function indexes were renumbered
            EditorUtility.SetDirty(config);
            AssetDatabase.SaveAssetIfDirty(config);
            return true;
        }
        catch (Exception e)
        {
            Debug.LogException(e);
            return false;
        }
        finally
        {
            EditorUtility.ClearProgressBar();
            config.InvalidatePoseSet();
            AssetDatabase.Refresh();
        }
    }

    /// <summary>
    /// Fit the value function for <see cref="MotionFieldConfig.seed"/> and write it beside the pose
    /// database. Sets <see cref="MotionFieldConfig.hasTrained"/> only when training actually produced one.
    /// </summary>
    /// <returns>The trainer's summary as JSON, or null when training failed.</returns>
    public static string TrainMotionField(MotionFieldConfig config) => TrainMotionField(config, config.seed);

    /// <summary>
    /// <see cref="TrainMotionField(MotionFieldConfig)"/> under <paramref name="seed"/>, writing that
    /// seed's value function. The config's own <see cref="MotionFieldConfig.seed"/> is left alone.
    /// </summary>
    public static string TrainMotionField(MotionFieldConfig config, int seed)
    {
        var summaries = TrainMotionField(config, new[] { seed });
        return summaries != null && summaries.Count > 0 ? summaries[0] : null;
    }

    /// <summary>
    /// Fit value functions for every seed in <paramref name="seeds"/> in one pass, sharing one
    /// transition-table precompute across them.
    /// </summary>
    /// <returns>Per-seed trainer summaries as JSON in the same order as <paramref name="seeds"/>, or null on failure.</returns>
    public static IReadOnlyList<string> TrainMotionField(MotionFieldConfig config, IReadOnlyList<int> seeds)
    {
        if (seeds == null || seeds.Count == 0)
        {
            Debug.LogError($"[MotionField] '{config.name}': no training seeds supplied.", config);
            return null;
        }

        if (new HashSet<int>(seeds).Count != seeds.Count)
        {
            Debug.LogError($"[MotionField] '{config.name}': duplicate training seed in [{string.Join(", ", seeds)}].",
                config);
            return null;
        }

        List<string> summaryJsons = null;

        // A domain reload while the interpreter is mid-call takes the editor down with it, so hold
        // reloads off for the duration.
        EditorApplication.LockReloadAssemblies();
        try
        {
            PythonRuntime.EnsureInitialized();

            // Marshalled into Python as a callable. Training is synchronous on the main thread, so
            // this fires on the main thread too and may touch the editor UI directly.
            Action<string, double> report = (stage, fraction) =>
                EditorUtility.DisplayProgressBar("Training Motion Field", stage, (float)fraction);

            using (Py.GIL())
            {
                PyObject trainer = PythonRuntime.Import("motion_field.trainer", reload: true);

                using var pySeeds = new PyList();
                using var pyOutPaths = new PyList();
                for (var i = 0; i < seeds.Count; i++)
                {
                    using var pySeed = seeds[i].ToPython();
                    using var pyOutPath = config.GetValueFunctionPath(seeds[i]).ToPython();
                    pySeeds.Append(pySeed);
                    pyOutPaths.Append(pyOutPath);
                }

                using var args = new PyTuple(new PyObject[]
                {
                    config.GetAssetPath().ToPython(),
                    config.name.ToPython(),
                    pySeeds,
                    pyOutPaths,
                });

                using var kwargs = new PyDict();
                kwargs["k_neighbors"] = config.kNeighbors.ToPython();
                kwargs["theta_count"] = config.thetaCount.ToPython();
                kwargs["epochs"] = config.epochs.ToPython();
                kwargs["gamma"] = ((double)config.gamma).ToPython();
                kwargs["tug_ratio"] = ((double)config.tugRatio).ToPython();
                kwargs["pos_weight"] = ((double)config.posWeight).ToPython();
                kwargs["vel_weight"] = ((double)config.velWeight).ToPython();
                kwargs["bone_weights"] = MotionFieldBoneWeights.ToPython(config);
                kwargs["locomotion_factor"] = ((double)config.locomotionFactor).ToPython();
                kwargs["locomotion_speed_threshold"] =
                    ((double)config.locomotionSpeedThreshold).ToPython();
                kwargs["travel_factor"] = ((double)config.travelFactor).ToPython();
                kwargs["speed_factor"] = ((double)config.speedFactor).ToPython();
                kwargs["speed_count"] = config.speedCount.ToPython();
                kwargs["min_speed"] = ((double)config.minTargetSpeed).ToPython();
                kwargs["max_speed"] = ((double)config.maxTargetSpeed).ToPython();
                kwargs["device"] = config.DeviceName.ToPython();
                kwargs["knn_chunk"] = config.knnChunk.ToPython();
                kwargs["state_chunk"] = config.stateChunk.ToPython();
                kwargs["progress"] = report.ToPython();

                using PyObject summaries = trainer.InvokeMethod("train_seeds", args, kwargs);
                var count = (int)summaries.Length();
                var results = new List<string>(count);
                for (var i = 0; i < count; i++)
                {
                    using PyObject summary = summaries[i];
                    Debug.Log($"[MotionField] {summary}");
                    results.Add(PythonRuntime.ToJson(summary));
                }

                // Only on success: if train_seeds() throws, the old value functions on disk are still stale.
                config.hasTrained = true;
                EditorUtility.SetDirty(config);
                AssetDatabase.SaveAssetIfDirty(config);
                summaryJsons = results;
            }

            GC.KeepAlive(report);
        }
        catch (Exception e)
        {
            Debug.LogException(e);
        }
        finally
        {
            EditorUtility.ClearProgressBar();
            EditorApplication.UnlockReloadAssemblies();
            AssetDatabase.Refresh();
        }

        return summaryJsons;
    }

    /// <summary>
    /// Fit the UMAP projection of the database. Same execution model as
    /// <see cref="TrainMotionField"/>: in-process, synchronous, reloads locked out.
    /// </summary>
    /// <returns>The embedding's summary as JSON, or null when it failed.</returns>
    public static string ComputeEmbedding(MotionFieldConfig config)
    {
        string summaryJson = null;

        EditorApplication.LockReloadAssemblies();
        try
        {
            PythonRuntime.EnsureInitialized();

            Action<string, double> report = (stage, fraction) =>
                EditorUtility.DisplayProgressBar("Embedding Motion Field", stage, (float)fraction);

            using (Py.GIL())
            {
                PyObject embedding = PythonRuntime.Import("motion_field.embedding", reload: true);

                using var args = new PyTuple(new[]
                {
                    config.GetAssetPath().ToPython(),
                    config.name.ToPython(),
                    config.GetEmbeddingPath().ToPython(),
                });

                using var kwargs = new PyDict();
                kwargs["feature_mode"] = config.UmapFeatureModeName.ToPython();
                kwargs["n_components"] = config.umapComponents.ToPython();
                kwargs["n_neighbors"] = config.umapNeighbors.ToPython();
                kwargs["min_dist"] = ((double)config.umapMinDist).ToPython();
                kwargs["device"] = config.DeviceName.ToPython();
                kwargs["seed"] = config.umapSeed.ToPython();
                kwargs["knn_chunk"] = config.knnChunk.ToPython();
                kwargs["pos_weight"] = ((double)config.posWeight).ToPython();
                kwargs["vel_weight"] = ((double)config.velWeight).ToPython();
                kwargs["bone_weights"] = MotionFieldBoneWeights.ToPython(config);
                kwargs["progress"] = report.ToPython();

                using PyObject summary = embedding.InvokeMethod("compute_embedding", args, kwargs);
                Debug.Log($"[MotionField] {summary}");
                summaryJson = PythonRuntime.ToJson(summary);
            }

            GC.KeepAlive(report);
        }
        catch (Exception e)
        {
            Debug.LogException(e);
        }
        finally
        {
            EditorUtility.ClearProgressBar();
            EditorApplication.UnlockReloadAssemblies();
            AssetDatabase.Refresh();
        }

        return summaryJson;
    }

    private static string ProjectRelative(string absolute)
    {
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        var full = Path.GetFullPath(absolute);
        return full.StartsWith(root, StringComparison.OrdinalIgnoreCase)
            ? full.Substring(root.Length).TrimStart(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
            : full;
    }
}
}