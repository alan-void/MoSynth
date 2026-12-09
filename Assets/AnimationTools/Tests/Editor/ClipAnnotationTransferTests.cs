using System.Collections.Generic;
using AnimationTools.Editor;
using GameplayTags;
using NUnit.Framework;
using UnityEngine;

namespace AnimationTools.Tests
{
    public class ClipAnnotationTransferTests
    {
        private readonly List<Object> _created = new();

        [TearDown]
        public void TearDown()
        {
            foreach (var obj in _created) Object.DestroyImmediate(obj);
            _created.Clear();
        }

        private AnnotatedAnimationClip MakeClip(int startFrame = 0, int endFrame = 100)
        {
            var clip = ScriptableObject.CreateInstance<AnnotatedAnimationClip>();
            clip.startFrame = startFrame;
            clip.endFrame = endFrame;
            _created.Add(clip);
            return clip;
        }

        private GameplayTagSO MakeTag(string name, GameplayTagSO parent = null)
        {
            var tag = ScriptableObject.CreateInstance<GameplayTagSO>();
            tag.name = name;
            tag.UpdateName(name);
            if (parent != null) tag.SetParent(parent);
            _created.Add(tag);
            return tag;
        }

        [Test]
        public void CopiesTagChannelsAndGaitPhaseWhilePreservingTargetSliceAndOtherTags()
        {
            var contact = MakeTag("contact");
            var leftFoot = MakeTag("LeftFoot", contact);
            var leftToe = MakeTag("LeftToe", contact);
            var rightFoot = MakeTag("RightFoot", contact);
            var action = MakeTag("action");
            var walk = MakeTag("walk", action);

            var source = MakeClip(0, 200);
            source.components.Add(new AnimationTagComponent
            {
                channels = new List<AnimationTagging.TagChannel>
                {
                    new() { tag = leftFoot, toggles = new List<int> { 5, 25, 45, 65 } },
                    new() { tag = leftToe, toggles = new List<int> { 10, 30 } }
                }
            });
            source.components.Add(new GaitPhaseComponent
            {
                contactSource = GaitPhaseComponent.ContactSource.Tags,
                leftContactQuery = new GameplayTagQuery(any: new GameplayTagSet(new[] { leftFoot, leftToe })),
                rightContactQuery = new GameplayTagQuery(any: new GameplayTagSet(new[] { rightFoot })),
                footfalls = new List<GaitPhase.Footfall>
                {
                    new(5, GaitPhase.Foot.Left),
                    new(25, GaitPhase.Foot.Right)
                },
                standingSpeed = 0.15f,
                standingPeriod = 1.2f
            });

            var target = MakeClip(20, 150);
            target.components.Add(new AnimationTagComponent
            {
                channels = new List<AnimationTagging.TagChannel>
                {
                    new() { tag = walk, toggles = new List<int> { 0, 100 } },
                    new() { tag = leftFoot, toggles = new List<int> { 1, 2 } }
                }
            });
            target.components.Add(new GaitPhaseComponent
            {
                leftContactBoneName = "mixamorig:LeftToeBase",
                rightContactBoneName = "mixamorig:RightToeBase"
            });

            var result = ClipAnnotationTransfer.CopyComponents(source, target, 30f, 30f, 200);

            Assert.AreEqual(2, result.TagChannelsCopied);
            Assert.AreEqual(6, result.TagKeysCopied);
            Assert.AreEqual(2, result.FootfallsCopied);
            Assert.AreEqual(0, result.OutOfRangeFrames);

            // Slice is untouched.
            Assert.AreEqual(20, target.startFrame);
            Assert.AreEqual(150, target.endFrame);

            // Unrelated tag channel is preserved; source channels replaced/added.
            Assert.IsTrue(target.TryGetComponent<AnimationTagComponent>(out var targetTags));
            Assert.AreEqual(3, targetTags.channels.Count);
            Assert.IsTrue(targetTags.IsOn(walk, 50));
            Assert.IsTrue(targetTags.IsOn(leftFoot, 15));
            Assert.IsFalse(targetTags.IsOn(leftFoot, 1));
            Assert.IsTrue(targetTags.IsOn(leftToe, 20));

            // Gait phase copied with deep-cloned queries and target bone names preserved.
            Assert.IsTrue(target.TryGetComponent<GaitPhaseComponent>(out var targetGait));
            Assert.AreEqual(GaitPhaseComponent.ContactSource.Tags, targetGait.contactSource);
            Assert.AreEqual(2, targetGait.footfalls.Count);
            Assert.AreEqual(5, targetGait.footfalls[0].frame);
            Assert.AreEqual(GaitPhase.Foot.Left, targetGait.footfalls[0].foot);
            Assert.AreEqual(0.15f, targetGait.standingSpeed, 1e-5f);
            Assert.AreEqual("mixamorig:LeftToeBase", targetGait.leftContactBoneName);
            Assert.AreEqual("mixamorig:RightToeBase", targetGait.rightContactBoneName);

            // Mutating target query must not mutate source query.
            Assert.IsTrue(target.TryGetComponent<GaitPhaseComponent>(out var tg));
            Assert.IsTrue(source.TryGetComponent<GaitPhaseComponent>(out var sg));
            Assert.AreNotSame(sg.leftContactQuery, tg.leftContactQuery);
            Assert.AreNotSame(sg.leftContactQuery.Any, tg.leftContactQuery.Any);
            Assert.IsTrue(tg.leftContactQuery.Matches(new GameplayTagSet(new[] { leftToe })));
        }

        [Test]
        public void RemapsFramesWhenFrameRatesDiffer()
        {
            var contact = MakeTag("contact");
            var leftFoot = MakeTag("LeftFoot", contact);

            var source = MakeClip(0, 120);
            source.components.Add(new AnimationTagComponent
            {
                channels = new List<AnimationTagging.TagChannel>
                {
                    new() { tag = leftFoot, toggles = new List<int> { 10, 40, 119 } }
                }
            });
            source.components.Add(new GaitPhaseComponent
            {
                contactSource = GaitPhaseComponent.ContactSource.Tags,
                footfalls = new List<GaitPhase.Footfall>
                {
                    new(10, GaitPhase.Foot.Left),
                    new(40, GaitPhase.Foot.Right)
                }
            });

            var target = MakeClip(0, 60);
            var result = ClipAnnotationTransfer.CopyComponents(source, target, 60f, 30f, 60);

            Assert.AreEqual(0, result.OutOfRangeFrames);
            Assert.IsTrue(target.TryGetComponent<AnimationTagComponent>(out var targetTags));
            CollectionAssert.AreEqual(new[] { 5, 20, 59 }, targetTags.channels[0].toggles);

            Assert.IsTrue(target.TryGetComponent<GaitPhaseComponent>(out var targetGait));
            Assert.AreEqual(5, targetGait.footfalls[0].frame);
            Assert.AreEqual(20, targetGait.footfalls[1].frame);
        }

        [Test]
        public void ContactBoneResolutionMatchesPrefixedAndToeBaseSynonyms()
        {
            var root = new GameObject("mixamorig:Hips");
            var foot = new GameObject("mixamorig:LeftFoot");
            var toe = new GameObject("mixamorig:LeftToeBase");
            foot.transform.SetParent(root.transform);
            toe.transform.SetParent(foot.transform);
            _created.Add(root);

            var skeleton = new Skeleton(root.transform);

            Assert.AreEqual(1, AnimationTagTrack.ResolveContactBone(skeleton, "LeftFoot"));
            Assert.AreEqual(2, AnimationTagTrack.ResolveContactBone(skeleton, "LeftToe"));
            Assert.AreEqual(2, AnimationTagTrack.ResolveContactBone(skeleton, "LeftToeBase"));
            Assert.AreEqual(-1, AnimationTagTrack.ResolveContactBone(skeleton, "RightFoot"));
        }

        [Test]
        public void PoseExtractorReadsTaggedContactsAcrossPrefixesSynonymsAndSlices()
        {
            var contact = MakeTag("contact");
            var leftToe = MakeTag("LeftToe", contact);
            var rightFoot = MakeTag("RightFoot", contact);

            var clip = MakeClip(10, 20);
            clip.components.Add(new AnimationTagComponent
            {
                channels = new List<AnimationTagging.TagChannel>
                {
                    new() { tag = leftToe, toggles = new List<int> { 8, 13, 17 } },
                    new() { tag = rightFoot, toggles = new List<int> { 12, 16 } }
                }
            });

            var flags = PoseExtractor.ReadTaggedContacts(
                clip,
                new[] { "mixamorig:LeftToeBase", "mixamorig:RightFoot", "mixamorig:RightToeBase" },
                startFrame: 10, frameCount: 8, out var missing);

            // Slice frames 0..7 correspond to clip frames 10..17.
            // LeftToe is on for [8,13) and [17,inf) -> slice frames 0,1,2 and 7.
            CollectionAssert.AreEqual(new[] { true, true, true, false, false, false, false, true }, flags[0]);
            // RightFoot is on for [12,16) -> slice frames 2,3,4,5.
            CollectionAssert.AreEqual(new[] { false, false, true, true, true, true, false, false }, flags[1]);
            // Missing RightToeBase stays false and is reported.
            CollectionAssert.AreEqual(new bool[8], flags[2]);
            CollectionAssert.AreEqual(new[] { "mixamorig:RightToeBase" }, missing);
        }
    }
}
