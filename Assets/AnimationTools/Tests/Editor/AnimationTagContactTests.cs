using System.Collections.Generic;
using GameplayTags;
using NUnit.Framework;
using UnityEngine;

namespace AnimationTools.Tests
{
    /// <summary>
    /// Per-frame query matches over tag channels, which is how a gait phase reads foot contacts
    /// annotated as <c>contact.&lt;Bone&gt;</c> tags.
    /// </summary>
    /// <remarks>
    /// The tagged contact path of <see cref="GaitPhaseComponent"/> is only checked up to the point
    /// it needs frames, because a clip's frame count needs a persistent clip asset.
    /// </remarks>
    public class AnimationTagContactTests
    {
        private readonly List<Object> _created = new();

        [TearDown]
        public void TearDown()
        {
            foreach (var asset in _created) Object.DestroyImmediate(asset);
            _created.Clear();
        }

        private GameplayTagSO Tag(string name, GameplayTagSO parent = null)
        {
            var tag = ScriptableObject.CreateInstance<GameplayTagSO>();
            tag.name = name;
            tag.UpdateName(name);
            if (parent) tag.SetParent(parent);

            _created.Add(tag);
            return tag;
        }

        private static AnimationTagging.TagChannel Channel(GameplayTagSO tag, params int[] toggles) =>
            new() { tag = tag, toggles = new List<int>(toggles) };

        private static GameplayTagQuery Any(params GameplayTagSO[] tags) =>
            new(any: new GameplayTagSet(tags));

        private static GameplayTagQuery All(params GameplayTagSO[] tags) =>
            new(all: new GameplayTagSet(tags));

        private static bool[] Expected(int length, params (int start, int end)[] spans)
        {
            var expected = new bool[length];
            foreach (var (start, end) in spans)
            {
                for (var frame = start; frame < end; frame++) expected[frame] = true;
            }

            return expected;
        }

        // ---- MatchingFrames ----

        [Test]
        public void ASingleChannelMatchesExactlyItsOnFrames()
        {
            var contact = Tag("contact");
            var heel = Tag("LeftFoot", contact);

            var matches = AnimationTagging.MatchingFrames(new[] { Channel(heel, 3, 7, 12, 15) },
                All(heel), 0, 20);

            Assert.AreEqual(Expected(20, (3, 7), (12, 15)), matches);
        }

        [Test]
        public void AnAnyQueryOverTwoChannelsIsTheirUnion()
        {
            var contact = Tag("contact");
            var heel = Tag("LeftFoot", contact);
            var toe = Tag("LeftToeBase", contact);

            var matches = AnimationTagging.MatchingFrames(
                new[] { Channel(heel, 2, 8), Channel(toe, 6, 11) }, Any(heel, toe), 0, 16);

            Assert.AreEqual(Expected(16, (2, 11)), matches);
        }

        [Test]
        public void AWindowStartingMidSpanReportsTheChannelAlreadyOn()
        {
            // A key before the window still counts: the foot went down before the slice began.
            var heel = Tag("LeftFoot", Tag("contact"));

            var matches = AnimationTagging.MatchingFrames(new[] { Channel(heel, 2, 9) }, All(heel),
                5, 12);

            Assert.AreEqual(Expected(7, (0, 4)), matches);
        }

        [Test]
        public void AQueryNoFrameSatisfiesIsAllFalse()
        {
            var contact = Tag("contact");
            var heel = Tag("LeftFoot", contact);
            var toe = Tag("LeftToeBase", contact);

            // The two channels never overlap, so requiring both matches nowhere.
            var matches = AnimationTagging.MatchingFrames(
                new[] { Channel(heel, 0, 5), Channel(toe, 5, 10) }, All(heel, toe), 0, 10);

            Assert.AreEqual(new bool[10], matches);
        }

        [Test]
        public void AParentQueryMatchesAChannelTaggedBelowIt()
        {
            var contact = Tag("contact");
            var toe = Tag("RightToeBase", contact);

            var matches = AnimationTagging.MatchingFrames(new[] { Channel(toe, 4, 6) },
                All(contact), 0, 8);

            Assert.AreEqual(Expected(8, (4, 6)), matches);
        }

        // ---- GaitPhaseComponent, tagged contacts ----

        private AnnotatedAnimationClip Clip()
        {
            var clip = ScriptableObject.CreateInstance<AnnotatedAnimationClip>();
            _created.Add(clip);
            return clip;
        }

        [Test]
        public void TaggedContactsNeedATagComponent()
        {
            var clip = Clip();
            var gait = new GaitPhaseComponent { contactSource = GaitPhaseComponent.ContactSource.Tags };
            clip.components.Add(gait);

            Assert.IsFalse(gait.TryDetectSliceContacts(clip, out _, out var error));
            StringAssert.Contains("AnimationTagComponent", error);
        }

        [Test]
        public void TaggedContactsRefuseAnEmptyQuery()
        {
            // An empty query matches every frame, which would read as a foot that never lifts.
            var contact = Tag("contact");
            var clip = Clip();
            var gait = new GaitPhaseComponent
            {
                contactSource = GaitPhaseComponent.ContactSource.Tags,
                leftContactQuery = Any(Tag("LeftFoot", contact))
            };

            clip.components.Add(gait);
            clip.components.Add(new AnimationTagComponent());

            Assert.IsFalse(gait.TryDetectSliceContacts(clip, out _, out var error));
            StringAssert.Contains("right", error);
        }
    }
}
