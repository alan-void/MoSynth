using System;
using System.Collections.Generic;
using System.Linq;
using AnimationTools;
using MotionField;
using MotionMatching;
using Pfnn;
using UnityEditor;
using UnityEngine;

namespace Reproduction
{
    /// <summary>
    /// Replaces the Edinburgh benchmark configs' clip lists with the 70 full-length 30 fps
    /// retargeted HoldenEdinburgh clips, placing <c>edin_locomotion_valid_*</c> at the tail so
    /// contiguous-tail validation splits land inside Holden's validation takes, and enables
    /// mirroring since the raw takes are unmirrored.
    /// </summary>
    public static class HoldenEdinburghConfigSetup
    {
        private const string ClipsFolder = "Assets/Animation/AnnotatedClips/Retargeted/YBot/HoldenEdinburgh";

        private static readonly string[] ConfigPaths =
        {
            "Assets/Animation/Configs/YBot/MotionMatching/MM_YBot_EdinburghLoco.asset",
            "Assets/Animation/Configs/YBot/Pfnn/PFNN_YBot_EdinburghLoco.asset",
            "Assets/Animation/Configs/YBot/MotionField/MF_YBot_EdinburghLoco.asset",
        };

        [MenuItem("MoSynth/Reproduction/Wire HoldenEdinburgh Clips Into EdinburghLoco Configs")]
        public static void WireConfigs()
        {
            var clips = LoadOrderedClips();
            if (clips.Count == 0)
            {
                Debug.LogError($"[HoldenEdinburghConfigSetup] No clips found under {ClipsFolder}.");
                return;
            }

            foreach (var path in ConfigPaths)
            {
                var asset = AssetDatabase.LoadAssetAtPath<ScriptableObject>(path);
                if (asset == null)
                {
                    Debug.LogWarning($"[HoldenEdinburghConfigSetup] Missing config: {path}");
                    continue;
                }

                using (var so = new SerializedObject(asset))
                {
                    var clipsProp = so.FindProperty("animationClips");
                    if (clipsProp != null)
                    {
                        clipsProp.arraySize = clips.Count;
                        for (var i = 0; i < clips.Count; i++)
                        {
                            clipsProp.GetArrayElementAtIndex(i).objectReferenceValue = clips[i];
                        }
                    }

                    var mirrorProp = so.FindProperty("mirrorClips");
                    if (mirrorProp != null) mirrorProp.boolValue = true;

                    var hasDbProp = so.FindProperty("hasPoseDatabase");
                    if (hasDbProp != null) hasDbProp.boolValue = false;

                    var hasTrainedProp = so.FindProperty("hasTrained");
                    if (hasTrainedProp != null) hasTrainedProp.boolValue = false;

                    so.ApplyModifiedPropertiesWithoutUndo();
                }

                EditorUtility.SetDirty(asset);
                Debug.Log($"[HoldenEdinburghConfigSetup] Updated {asset.name}: {clips.Count} clips, mirrorClips=true.");
            }

            AssetDatabase.SaveAssets();
        }

        private static List<AnnotatedAnimationClip> LoadOrderedClips()
        {
            var guids = AssetDatabase.FindAssets("t:AnnotatedAnimationClip", new[] { ClipsFolder });
            var loaded = new List<AnnotatedAnimationClip>(guids.Length);
            foreach (var guid in guids)
            {
                var clip = AssetDatabase.LoadAssetAtPath<AnnotatedAnimationClip>(AssetDatabase.GUIDToAssetPath(guid));
                if (clip != null) loaded.Add(clip);
            }

            // Place edin_locomotion_valid_* last so PFNN/LMM's 10% tail split validates on Holden's validation takes.
            return loaded
                .OrderBy(c => c.name.StartsWith("edin_locomotion_valid_", StringComparison.OrdinalIgnoreCase) ? 1 : 0)
                .ThenBy(c => c.name, StringComparer.OrdinalIgnoreCase)
                .ToList();
        }
    }
}
