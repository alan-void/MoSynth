using System;
using System.Collections.Generic;
using System.IO;
using GameplayTags;
using GameplayTags.Editor;
using UnityEditor;
using UnityEngine;

namespace AnimationTools.Editor
{
    /// <summary>
    /// Applies per-bone contact toggle channels exported by <c>Tools/Retargeting/*_contacts.py</c>
    /// onto <see cref="AnnotatedAnimationClip"/> assets, updates each clip's
    /// <see cref="GaitPhaseComponent"/> to read from those contact tags, and re-detects footfalls.
    /// </summary>
    public static class ContactAnnotationImporter
    {
        private const string SlidingTagName = "quality.footSliding";

        [Serializable]
        private sealed class ContactChannel
        {
            public string bone;
            public int[] toggles;
        }

        [Serializable]
        private sealed class ContactTake
        {
            public string name;
            public bool sliding;
            public ContactChannel[] channels;
        }

        [Serializable]
        private sealed class ContactFile
        {
            public int fps;
            public ContactTake[] takes;
        }

        public readonly struct ApplyReport
        {
            public readonly int Applied;
            public readonly int Total;
            public readonly int Channels;
            public readonly int Keys;
            public readonly int Problems;
            public readonly int Footfalls;
            public readonly int RepeatedFeet;
            public readonly int DetectFailed;

            public ApplyReport(int applied, int total, int channels, int keys, int problems,
                int footfalls, int repeatedFeet, int detectFailed)
            {
                Applied = applied;
                Total = total;
                Channels = channels;
                Keys = keys;
                Problems = problems;
                Footfalls = footfalls;
                RepeatedFeet = repeatedFeet;
                DetectFailed = detectFailed;
            }

            public override string ToString() =>
                $"Applied {Applied}/{Total} clips ({Channels} channels, {Keys} keys, {Problems} problems); " +
                $"GaitPhase: {Footfalls} footfalls, {RepeatedFeet} repeated feet, {DetectFailed} failed.";
        }

        [MenuItem("MoSynth/Animation/Apply Contacts/HoldenEdinburgh (Base 70)")]
        public static void ApplyHoldenEdinburgh()
        {
            var report = Apply(
                "Assets/LFS/Animation/Original/HoldenEdinburgh/.batch/contacts.json",
                "Assets/Animation/AnnotatedClips/Original/HoldenEdinburgh",
                "LeftToeBase", "RightToeBase");
            Debug.Log($"[ContactAnnotationImporter] HoldenEdinburgh: {report}");
        }

        [MenuItem("MoSynth/Animation/Apply Contacts/LAFAN1 (Base 77)")]
        public static void ApplyLafan1()
        {
            var report = Apply(
                "Assets/LFS/Animation/Original/Lafan1/.batch/contacts.json",
                "Assets/Animation/AnnotatedClips/Original/Lafan1",
                "LeftToe", "RightToe");
            Debug.Log($"[ContactAnnotationImporter] LAFAN1: {report}");
        }

        public static ApplyReport Apply(string jsonPath, string clipFolder,
            string leftToeBone, string rightToeBone)
        {
            if (!File.Exists(jsonPath))
            {
                Debug.LogError($"[ContactAnnotationImporter] Missing contacts file: {jsonPath}");
                return default;
            }

            var file = JsonUtility.FromJson<ContactFile>(File.ReadAllText(jsonPath));
            if (file?.takes == null)
            {
                Debug.LogError($"[ContactAnnotationImporter] Could not parse {jsonPath}");
                return default;
            }

            var config = GameplayTagConfig.instance;
            var tags = new Dictionary<string, GameplayTagSO>();

            GameplayTagSO EnsureTag(string name)
            {
                if (!tags.TryGetValue(name, out var tag))
                {
                    tag = config.GetTag(name) ?? config.AddTag(name);
                    if (tag == null) throw new InvalidOperationException($"Could not create GameplayTag '{name}'.");
                    tags[name] = tag;
                }

                return tag;
            }

            // Create tags before StartAssetEditing so newly added child tags link onto their parent.
            var slidingTag = EnsureTag(SlidingTagName);
            EnsureTag("contact.LeftFoot");
            EnsureTag("contact." + leftToeBone);
            EnsureTag("contact.RightFoot");
            EnsureTag("contact." + rightToeBone);
            foreach (var take in file.takes)
            {
                if (take?.channels == null) continue;
                foreach (var ch in take.channels) EnsureTag("contact." + ch.bone);
            }

            GameplayTagQuery MakeSideQuery(string footBone, string toeBone)
            {
                var any = new GameplayTagSet();
                any.AddTag(EnsureTag("contact." + footBone));
                any.AddTag(EnsureTag("contact." + toeBone));
                return new GameplayTagQuery(any: any);
            }

            int applied = 0, channelsWritten = 0, keysWritten = 0, problems = 0;
            int totalFootfalls = 0, totalRepeats = 0, detectFailed = 0;

            try
            {
                AssetDatabase.StartAssetEditing();

                foreach (var take in file.takes)
                {
                    var assetPath = $"{clipFolder}/{take.name}.asset";
                    var clip = AssetDatabase.LoadAssetAtPath<AnnotatedAnimationClip>(assetPath);
                    if (clip == null)
                    {
                        Debug.LogError($"[ContactAnnotationImporter] Missing clip asset: {assetPath}");
                        problems++;
                        continue;
                    }

                    var frameCount = ((SkeletonAnimation)clip).FrameCount;
                    if (Mathf.Abs(clip.Clip.frameRate - file.fps) > 0.1f)
                    {
                        Debug.LogError($"[ContactAnnotationImporter] FPS mismatch on {take.name}: " +
                                       $"clip={clip.Clip.frameRate:0.###}, json={file.fps}");
                        problems++;
                        continue;
                    }

                    if (!clip.TryGetComponent<AnimationTagComponent>(out var tagComp))
                    {
                        tagComp = new AnimationTagComponent();
                        clip.components.Add(tagComp);
                    }

                    void SetChannel(GameplayTagSO tag, List<int> toggles)
                    {
                        AnimationTagging.Normalise(toggles);
                        tagComp.channels.RemoveAll(c => c != null && c.tag == tag);
                        tagComp.channels.Add(new AnimationTagging.TagChannel { tag = tag, toggles = toggles });
                        channelsWritten++;
                        keysWritten += toggles.Count;
                    }

                    foreach (var ch in take.channels)
                    {
                        var list = new List<int>(ch.toggles.Length);
                        foreach (var frame in ch.toggles)
                        {
                            if (frame < 0 || frame >= frameCount)
                            {
                                Debug.LogWarning($"[ContactAnnotationImporter] Out-of-range toggle {frame} " +
                                                 $"(frames={frameCount}) on {take.name}/{ch.bone}");
                                problems++;
                            }
                            else
                            {
                                list.Add(frame);
                            }
                        }

                        SetChannel(EnsureTag("contact." + ch.bone), list);
                    }

                    if (take.sliding)
                    {
                        SetChannel(slidingTag, new List<int> { 0 });
                    }
                    else
                    {
                        tagComp.channels.RemoveAll(c => c != null && c.tag == slidingTag);
                    }

                    if (!clip.TryGetComponent<GaitPhaseComponent>(out var phase))
                    {
                        phase = new GaitPhaseComponent();
                        clip.components.Add(phase);
                    }

                    phase.contactSource = GaitPhaseComponent.ContactSource.Tags;
                    phase.leftContactQuery = MakeSideQuery("LeftFoot", leftToeBone);
                    phase.rightContactQuery = MakeSideQuery("RightFoot", rightToeBone);

                    if (phase.TryDetect(clip, out _, out var detectError))
                    {
                        totalFootfalls += phase.footfalls.Count;
                        totalRepeats += GaitPhase.CountRepeatedFeet(phase.footfalls);
                    }
                    else
                    {
                        detectFailed++;
                        Debug.LogWarning($"[ContactAnnotationImporter] GaitPhase failed on {take.name}: {detectError}");
                    }

                    EditorUtility.SetDirty(clip);
                    clip.ReleaseLoadedData();
                    applied++;
                }
            }
            finally
            {
                AssetDatabase.StopAssetEditing();
                AssetDatabase.SaveAssets();
            }

            AnnotatedClipEditorWindow.RefreshOpenWindows();
            return new ApplyReport(applied, file.takes.Length, channelsWritten, keysWritten,
                problems, totalFootfalls, totalRepeats, detectFailed);
        }
    }
}
