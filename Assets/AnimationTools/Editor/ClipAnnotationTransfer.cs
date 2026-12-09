using System;
using System.Collections.Generic;
using System.IO;
using GameplayTags;
using UnityEditor;
using UnityEngine;

namespace AnimationTools.Editor
{
    /// <summary>
    /// Copies clip-local annotations (<see cref="AnimationTagComponent"/> and
    /// <see cref="GaitPhaseComponent"/>) from annotated source clips (such as original-skeleton
    /// captures) onto matching retargeted clips, remapping frame indices when frame rates differ.
    /// </summary>
    public static class ClipAnnotationTransfer
    {
        private const float FpsMatchTolerance = 0.1f;
        private const int FrameCountWarningTolerance = 2;

        public readonly struct CopyResult
        {
            public readonly int TagChannelsCopied;
            public readonly int TagKeysCopied;
            public readonly int FootfallsCopied;
            public readonly int OutOfRangeFrames;

            public CopyResult(int tagChannelsCopied, int tagKeysCopied, int footfallsCopied,
                int outOfRangeFrames)
            {
                TagChannelsCopied = tagChannelsCopied;
                TagKeysCopied = tagKeysCopied;
                FootfallsCopied = footfallsCopied;
                OutOfRangeFrames = outOfRangeFrames;
            }
        }

        public readonly struct TransferReport
        {
            public readonly int Copied;
            public readonly int TargetTotal;
            public readonly int Unmatched;
            public readonly int TagChannels;
            public readonly int TagKeys;
            public readonly int Footfalls;
            public readonly int Problems;

            public TransferReport(int copied, int targetTotal, int unmatched, int tagChannels,
                int tagKeys, int footfalls, int problems)
            {
                Copied = copied;
                TargetTotal = targetTotal;
                Unmatched = unmatched;
                TagChannels = tagChannels;
                TagKeys = tagKeys;
                Footfalls = footfalls;
                Problems = problems;
            }

            public override string ToString() =>
                $"Copied {Copied}/{TargetTotal} clips (unmatched={Unmatched}, problems={Problems}); " +
                $"tags: {TagChannels} channels / {TagKeys} keys; gait: {Footfalls} footfalls.";
        }

        [MenuItem("MoSynth/Animation/Copy Annotations/All Retargeted LAFAN1")]
        public static void CopyAllLafan1()
        {
            CopyLafan1ToYBot();
            CopyLafan1ToLafanCorrected();
        }

        [MenuItem("MoSynth/Animation/Copy Annotations/LAFAN1 -> YBot (Lafan1 + LafanHolden)")]
        public static void CopyLafan1ToYBot()
        {
            const string source = "Assets/Animation/AnnotatedClips/Original/Lafan1";
            var lafan = CopyFolder(source, "Assets/Animation/AnnotatedClips/Retargeted/YBot/Lafan1");
            Debug.Log($"[ClipAnnotationTransfer] LAFAN1 -> YBot/Lafan1: {lafan}");

            var holden = CopyFolder(source, "Assets/Animation/AnnotatedClips/Retargeted/YBot/LafanHolden");
            Debug.Log($"[ClipAnnotationTransfer] LAFAN1 -> YBot/LafanHolden: {holden}");
        }

        [MenuItem("MoSynth/Animation/Copy Annotations/LAFAN1 -> LafanCorrected (Lafan1)")]
        public static void CopyLafan1ToLafanCorrected()
        {
            var report = CopyFolder(
                "Assets/Animation/AnnotatedClips/Original/Lafan1",
                "Assets/Animation/AnnotatedClips/Retargeted/LafanCorrected/Lafan1");
            Debug.Log($"[ClipAnnotationTransfer] LAFAN1 -> LafanCorrected/Lafan1: {report}");
        }

        [MenuItem("MoSynth/Animation/Copy Annotations/HoldenEdinburgh -> YBot (HoldenEdinburgh)")]
        public static void CopyHoldenEdinburghToYBot()
        {
            var report = CopyFolder(
                "Assets/Animation/AnnotatedClips/Original/HoldenEdinburgh",
                "Assets/Animation/AnnotatedClips/Retargeted/YBot/HoldenEdinburgh");
            Debug.Log($"[ClipAnnotationTransfer] HoldenEdinburgh -> YBot/HoldenEdinburgh: {report}");
        }

        /// <summary>
        /// Configures every FBX in <c>Assets/LFS/Animation/Retargeted/YBot/HoldenEdinburgh</c> as
        /// Generic with compression off, creates/updates one <see cref="AnnotatedAnimationClip"/>
        /// per non-rest take under <c>Assets/Animation/AnnotatedClips/Retargeted/YBot/HoldenEdinburgh</c>,
        /// and copies the 60 fps <c>Original/HoldenEdinburgh</c> annotations onto them.
        /// </summary>
        [MenuItem("MoSynth/Animation/Setup HoldenEdinburgh YBot Clips")]
        public static void SetupHoldenEdinburghYBotClips()
        {
            const string fbxFolder = "Assets/LFS/Animation/Retargeted/YBot/HoldenEdinburgh";
            const string clipFolder = "Assets/Animation/AnnotatedClips/Retargeted/YBot/HoldenEdinburgh";
            const string origFolder = "Assets/Animation/AnnotatedClips/Original/HoldenEdinburgh";

            if (!AssetDatabase.IsValidFolder(fbxFolder))
            {
                Debug.LogError($"[ClipAnnotationTransfer] Missing FBX folder: {fbxFolder}");
                return;
            }

            // Ensure every FBX imports as Generic with no keyframe compression before reading clips.
            var modelGuids = AssetDatabase.FindAssets("t:Model", new[] { fbxFolder });
            foreach (var guid in modelGuids)
            {
                var path = AssetDatabase.GUIDToAssetPath(guid);
                var importer = AssetImporter.GetAtPath(path) as ModelImporter;
                if (importer == null) continue;

                var changed = false;
                if (importer.animationType != ModelImporterAnimationType.Generic)
                {
                    importer.animationType = ModelImporterAnimationType.Generic;
                    changed = true;
                }

                if (importer.avatarSetup != ModelImporterAvatarSetup.NoAvatar)
                {
                    importer.avatarSetup = ModelImporterAvatarSetup.NoAvatar;
                    changed = true;
                }

                if (importer.animationCompression != ModelImporterAnimationCompression.Off)
                {
                    importer.animationCompression = ModelImporterAnimationCompression.Off;
                    changed = true;
                }

                if (changed) importer.SaveAndReimport();
            }

            if (!AnnotatedClipFactory.EnsureFolder(clipFolder))
            {
                Debug.LogError($"[ClipAnnotationTransfer] Could not create folder: {clipFolder}");
                return;
            }

            int created = 0, updated = 0;
            try
            {
                AssetDatabase.StartAssetEditing();
                foreach (var guid in modelGuids)
                {
                    var path = AssetDatabase.GUIDToAssetPath(guid);
                    var model = AssetDatabase.LoadAssetAtPath<GameObject>(path);
                    if (!AnnotatedClipFactory.TryResolveModel(model, out var rootBone, out var clips, out var error))
                    {
                        Debug.LogError($"[ClipAnnotationTransfer] {path}: {error}");
                        continue;
                    }

                    foreach (var clip in clips)
                    {
                        if (string.Equals(clip.name, "T-Pose", StringComparison.OrdinalIgnoreCase)) continue;
                        var assetPath = AnnotatedClipFactory.AssetPathFor(clipFolder, clip.name);
                        AnnotatedClipFactory.CreateOrUpdate(clip, rootBone, assetPath, out var isNew);
                        if (isNew) created++;
                        else updated++;
                    }
                }
            }
            finally
            {
                AssetDatabase.StopAssetEditing();
                AssetDatabase.SaveAssets();
            }

            Debug.Log($"[ClipAnnotationTransfer] HoldenEdinburgh YBot clips: {created} created, {updated} updated.");
            var report = CopyFolder(origFolder, clipFolder);
            Debug.Log($"[ClipAnnotationTransfer] HoldenEdinburgh -> YBot/HoldenEdinburgh: {report}");
        }

        /// <summary>
        /// Copies annotations from clips in <paramref name="sourceFolder"/> onto matching clips in
        /// <paramref name="targetFolder"/>, matching each target by asset name or underlying clip
        /// take name. Target slices (<c>startFrame</c>/<c>endFrame</c>) and rig bindings are kept.
        /// </summary>
        public static TransferReport CopyFolder(string sourceFolder, string targetFolder)
        {
            if (!AssetDatabase.IsValidFolder(sourceFolder))
            {
                Debug.LogError($"[ClipAnnotationTransfer] Source folder not found: {sourceFolder}");
                return default;
            }

            if (!AssetDatabase.IsValidFolder(targetFolder))
            {
                Debug.LogError($"[ClipAnnotationTransfer] Target folder not found: {targetFolder}");
                return default;
            }

            var sourcesByKey = IndexSources(sourceFolder);
            var targetGuids = AssetDatabase.FindAssets("t:AnnotatedAnimationClip", new[] { targetFolder });

            int copied = 0, unmatched = 0, totalChannels = 0, totalKeys = 0, totalFootfalls = 0, problems = 0;

            try
            {
                AssetDatabase.StartAssetEditing();

                foreach (var guid in targetGuids)
                {
                    var targetPath = AssetDatabase.GUIDToAssetPath(guid);
                    var target = AssetDatabase.LoadAssetAtPath<AnnotatedAnimationClip>(targetPath);
                    if (target == null) continue;

                    var source = FindMatch(target, sourcesByKey);
                    if (source == null)
                    {
                        unmatched++;
                        continue;
                    }

                    if (source.Clip == null || target.Clip == null)
                    {
                        Debug.LogError($"[ClipAnnotationTransfer] Missing AnimationClip on pair " +
                                       $"{source.name} -> {target.name}.");
                        problems++;
                        continue;
                    }

                    var sourceFps = source.Clip.frameRate;
                    var targetFps = target.Clip.frameRate;
                    var sourceFrames = ((SkeletonAnimation)source).FrameCount;
                    var targetFrames = ((SkeletonAnimation)target).FrameCount;

                    var expectedTargetFrames = Mathf.RoundToInt(sourceFrames * (targetFps / sourceFps));
                    if (Mathf.Abs(targetFrames - expectedTargetFrames) > FrameCountWarningTolerance)
                    {
                        Debug.LogWarning($"[ClipAnnotationTransfer] Frame count mismatch on {target.name}: " +
                                         $"source={sourceFrames}@{sourceFps:0.##}fps (expected ~{expectedTargetFrames}), " +
                                         $"target={targetFrames}@{targetFps:0.##}fps.");
                        problems++;
                    }

                    var result = CopyComponents(source, target, sourceFps, targetFps, targetFrames);
                    if (result.OutOfRangeFrames > 0)
                    {
                        Debug.LogWarning($"[ClipAnnotationTransfer] Dropped {result.OutOfRangeFrames} " +
                                         $"out-of-range annotation frame(s) on {target.name}.");
                        problems++;
                    }

                    totalChannels += result.TagChannelsCopied;
                    totalKeys += result.TagKeysCopied;
                    totalFootfalls += result.FootfallsCopied;

                    EditorUtility.SetDirty(target);
                    target.ReleaseLoadedData();
                    source.ReleaseLoadedData();
                    copied++;
                }
            }
            finally
            {
                AssetDatabase.StopAssetEditing();
                AssetDatabase.SaveAssets();
            }

            AnnotatedClipEditorWindow.RefreshOpenWindows();
            return new TransferReport(copied, targetGuids.Length, unmatched, totalChannels, totalKeys,
                totalFootfalls, problems);
        }

        /// <summary>
        /// Copies <see cref="AnimationTagComponent"/> channels and <see cref="GaitPhaseComponent"/>
        /// state from <paramref name="source"/> onto <paramref name="target"/> without altering the
        /// target's slice, rig, or unrelated tag channels.
        /// </summary>
        public static CopyResult CopyComponents(AnnotatedAnimationClip source, AnnotatedAnimationClip target,
            float sourceFps, float targetFps, int targetFrameCount)
        {
            if (source == null) throw new ArgumentNullException(nameof(source));
            if (target == null) throw new ArgumentNullException(nameof(target));
            if (sourceFps <= 0f || targetFps <= 0f)
                throw new ArgumentOutOfRangeException(nameof(sourceFps), "Frame rates must be positive.");

            int channelsCopied = 0, keysCopied = 0, footfallsCopied = 0, outOfRange = 0;

            if (source.TryGetComponent<AnimationTagComponent>(out var sourceTags))
            {
                if (!target.TryGetComponent<AnimationTagComponent>(out var targetTags))
                {
                    targetTags = new AnimationTagComponent();
                    target.components.Add(targetTags);
                }

                targetTags.isEnabled = sourceTags.isEnabled;
                if (sourceTags.channels != null)
                {
                    foreach (var channel in sourceTags.channels)
                    {
                        if (channel?.tag == null) continue;

                        var toggles = RemapFrames(channel.toggles, sourceFps, targetFps, targetFrameCount,
                            ref outOfRange);
                        AnimationTagging.Normalise(toggles);

                        targetTags.channels.RemoveAll(c => c != null && c.tag == channel.tag);
                        targetTags.channels.Add(new AnimationTagging.TagChannel
                        {
                            tag = channel.tag,
                            toggles = toggles
                        });
                        channelsCopied++;
                        keysCopied += toggles.Count;
                    }
                }
            }

            if (source.TryGetComponent<GaitPhaseComponent>(out var sourceGait))
            {
                if (!target.TryGetComponent<GaitPhaseComponent>(out var targetGait))
                {
                    targetGait = new GaitPhaseComponent();
                    target.components.Add(targetGait);
                }

                targetGait.isEnabled = sourceGait.isEnabled;
                targetGait.contactSource = sourceGait.contactSource;
                targetGait.leftContactQuery = CloneQuery(sourceGait.leftContactQuery);
                targetGait.rightContactQuery = CloneQuery(sourceGait.rightContactQuery);
                targetGait.contactVelocityThreshold = sourceGait.contactVelocityThreshold;
                targetGait.contactHeightTolerance = sourceGait.contactHeightTolerance;
                targetGait.smoothingRadius = sourceGait.smoothingRadius;
                targetGait.standingSpeed = sourceGait.standingSpeed;
                targetGait.standingPeriod = sourceGait.standingPeriod;

                var copiedFootfalls = new List<GaitPhase.Footfall>();
                if (sourceGait.footfalls != null)
                {
                    var sameFps = Mathf.Abs(sourceFps - targetFps) <= FpsMatchTolerance;
                    foreach (var footfall in sourceGait.footfalls)
                    {
                        if (!TryRemapFrame(footfall.frame, sourceFps, targetFps, targetFrameCount, sameFps,
                                out var mapped))
                        {
                            outOfRange++;
                            continue;
                        }

                        copiedFootfalls.Add(new GaitPhase.Footfall(mapped, footfall.foot));
                    }
                }

                copiedFootfalls.Sort((a, b) => a.frame.CompareTo(b.frame));
                targetGait.footfalls = copiedFootfalls;
                footfallsCopied = copiedFootfalls.Count;
            }

            return new CopyResult(channelsCopied, keysCopied, footfallsCopied, outOfRange);
        }

        public static GameplayTagQuery CloneQuery(GameplayTagQuery source)
        {
            if (source == null) return new GameplayTagQuery();

            return new GameplayTagQuery(
                all: new GameplayTagSet(source.All),
                any: new GameplayTagSet(source.Any),
                none: new GameplayTagSet(source.None));
        }

        public static int RemapFrame(int sourceFrame, float sourceFps, float targetFps)
        {
            if (Mathf.Abs(sourceFps - targetFps) <= FpsMatchTolerance) return sourceFrame;
            return Mathf.RoundToInt(sourceFrame * (targetFps / sourceFps));
        }

        private static List<int> RemapFrames(IReadOnlyList<int> frames, float sourceFps, float targetFps,
            int targetFrameCount, ref int outOfRange)
        {
            var result = new List<int>();
            if (frames == null) return result;

            var sameFps = Mathf.Abs(sourceFps - targetFps) <= FpsMatchTolerance;
            foreach (var frame in frames)
            {
                if (!TryRemapFrame(frame, sourceFps, targetFps, targetFrameCount, sameFps, out var mapped))
                {
                    outOfRange++;
                    continue;
                }

                result.Add(mapped);
            }

            return result;
        }

        private static bool TryRemapFrame(int sourceFrame, float sourceFps, float targetFps,
            int targetFrameCount, bool sameFps, out int mapped)
        {
            mapped = sameFps ? sourceFrame : Mathf.RoundToInt(sourceFrame * (targetFps / sourceFps));
            if (targetFrameCount <= 0) return mapped >= 0;

            // Resampling can round a last-frame key onto targetFrameCount; keep it on the final frame.
            if (!sameFps && mapped == targetFrameCount) mapped = targetFrameCount - 1;
            return mapped >= 0 && mapped < targetFrameCount;
        }

        private static Dictionary<string, AnnotatedAnimationClip> IndexSources(string sourceFolder)
        {
            var map = new Dictionary<string, AnnotatedAnimationClip>(StringComparer.OrdinalIgnoreCase);
            var guids = AssetDatabase.FindAssets("t:AnnotatedAnimationClip", new[] { sourceFolder });
            foreach (var guid in guids)
            {
                var path = AssetDatabase.GUIDToAssetPath(guid);
                var clip = AssetDatabase.LoadAssetAtPath<AnnotatedAnimationClip>(path);
                if (clip == null) continue;

                map[Path.GetFileNameWithoutExtension(path)] = clip;
                if (clip.Clip != null && !string.IsNullOrEmpty(clip.Clip.name) && !map.ContainsKey(clip.Clip.name))
                {
                    map[clip.Clip.name] = clip;
                }
            }

            return map;
        }

        private static AnnotatedAnimationClip FindMatch(AnnotatedAnimationClip target,
            Dictionary<string, AnnotatedAnimationClip> sourcesByKey)
        {
            if (sourcesByKey.TryGetValue(target.name, out var byAssetName)) return byAssetName;

            if (target.Clip != null && !string.IsNullOrEmpty(target.Clip.name)
                && sourcesByKey.TryGetValue(target.Clip.name, out var byTakeName))
            {
                return byTakeName;
            }

            return null;
        }
    }
}
