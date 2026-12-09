using System;
using System.Collections.Generic;
using GameplayTags;
using UnityEngine;

namespace AnimationTools
{
/// <summary>
/// The footfalls a clip's gait phase is built from, and the settings used to find them.
/// </summary>
/// <remarks>
/// Phase is stored as its anchors rather than a baked curve, because anchors are what an author can
/// correct; a stretch with no anchors is answered by the standing rule. Detection settings are per
/// clip because one contact threshold cannot serve clips at different speeds. See
/// openwiki/animation-tools/animation-sources.md.
/// </remarks>
[Serializable]
public sealed class GaitPhaseComponent : AnimationClipComponent
{
    [Tooltip("Frames a foot was planted on, numbered against the whole clip. Detected, then " +
             "corrected by hand where the detection was wrong.")]
    public List<GaitPhase.Footfall> footfalls = new();

    /// <summary>Where a foot's per-frame contact flags come from.</summary>
    public enum ContactSource
    {
        /// <summary>Thresholded from the contact bone's speed and height.</summary>
        Measured,

        /// <summary>Read from the clip's <see cref="AnimationTagComponent"/> channels.</summary>
        Tags
    }

    [Header("Detection")]
    [Tooltip("Measured thresholds each foot's bone speed and height; Tags reads the clip's tag " +
             "channels through the two contact queries.")]
    public ContactSource contactSource = ContactSource.Measured;

    [Tooltip("The left foot counts as planted on frames where this query matches the clip's tag " +
             "channels. Typically 'any' of the left heel and toe contact tags.")]
    public GameplayTagQuery leftContactQuery = new();

    [Tooltip("The right foot counts as planted on frames where this query matches the clip's tag " +
             "channels. Typically 'any' of the right heel and toe contact tags.")]
    public GameplayTagQuery rightContactQuery = new();

    [Tooltip("Bone whose speed decides left foot contact. Empty picks by name (LeftToe, then LeftFoot).")]
    public string leftContactBoneName;

    [Tooltip("Bone whose speed decides right foot contact. Empty picks by name (RightToe, then RightFoot).")]
    public string rightContactBoneName;

    [Tooltip("Foot speed below which a toe counts as planted, in m/s, measured in the character's " +
             "own frame. Raise it for a faster clip.")]
    [Min(0f)]
    public float contactVelocityThreshold = GaitMeasure.DefaultContactVelocityThreshold;

    [Tooltip("Height above the bone's lowest heights in the clip within which a toe can count as " +
             "planted, in metres. Keeps a toe that slows in mid-air from counting as a contact.")]
    [Min(0f)]
    public float contactHeightTolerance = GaitMeasure.DefaultContactHeightTolerance;

    [Tooltip("Half-width of the median filter over the raw contact flags, in frames. Removes " +
             "chatter; too large erases a short stance.")]
    [Min(0)]
    public int smoothingRadius = GaitMeasure.DefaultSmoothingRadius;

    [Header("Standing")]
    [Tooltip("Travel speed below which the character counts as standing, in m/s. A stretch with " +
             "no footfalls is a stand only if it is also this slow; otherwise it is a missed " +
             "contact and stays unusable.")]
    [Min(0f)]
    public float standingSpeed = 0.1f;

    [Tooltip("Seconds per cycle a standing stretch sweeps its phase at. Zero holds the phase " +
             "still instead, which drops those frames from training.")]
    [Min(0f)]
    public float standingPeriod = 1f;

    public override string Describe()
    {
        if (footfalls == null || footfalls.Count == 0) return "no footfalls detected";

        var repeats = GaitPhase.CountRepeatedFeet(footfalls);
        var summary = $"{footfalls.Count} footfalls";
        return repeats == 0 ? summary : $"{summary}, {repeats} missed contacts";
    }

    /// <summary>Phase and rate for every frame of the clip, from the current footfalls.</summary>
    /// <remarks>
    /// Covers the whole clip rather than the slice, because the anchors do: an anchor just past the
    /// trim still tells the frames before it what their cycle is.
    /// </remarks>
    public void Evaluate(AnnotatedAnimationClip clip, out float[] phase, out float[] phaseRate) =>
        Evaluate(clip, false, out phase, out phaseRate);

    /// <summary>
    /// As <see cref="Evaluate(AnnotatedAnimationClip, out float[], out float[])"/>, with every
    /// footfall's foot swapped when <paramref name="mirrored"/> — the phase of the clip's
    /// left-to-right mirror image, which still starts its cycle on a right footfall.
    /// </summary>
    public void Evaluate(AnnotatedAnimationClip clip, bool mirrored, out float[] phase, out float[] phaseRate)
    {
        var frameCount = Mathf.Max(0, clip != null ? ((SkeletonAnimation)clip).FrameCount : 0);
        phase = new float[frameCount];
        phaseRate = new float[frameCount];
        if (frameCount == 0) return;

        // Without a skeleton there is nothing to measure travel against, so the standing rule stays
        // off and every anchorless stretch is held, which is the safe reading.
        var skeleton = clip.Skeleton;
        var speed = skeleton != null ? GaitMeasure.GroundSpeed(clip, skeleton, 0, frameCount) : null;

        var anchors = mirrored && footfalls != null ? SwapFeet(footfalls) : footfalls;
        GaitPhase.Evaluate(anchors, clip.FrameTime, speed, standingSpeed, standingPeriod,
            phase, phaseRate);
    }

    private static List<GaitPhase.Footfall> SwapFeet(List<GaitPhase.Footfall> source)
    {
        var swapped = new List<GaitPhase.Footfall>(source.Count);
        foreach (var footfall in source)
        {
            var otherFoot = footfall.foot == GaitPhase.Foot.Left ? GaitPhase.Foot.Right : GaitPhase.Foot.Left;
            swapped.Add(new GaitPhase.Footfall(footfall.frame, otherFoot));
        }

        return swapped;
    }

    /// <summary>
    /// Whether each foot is planted on each frame of the clip's <c>[startFrame, endFrame)</c> slice,
    /// by this component's settings. Index <c>frame * 2</c> is left, <c>+ 1</c> right, slice-local.
    /// </summary>
    /// <remarks>
    /// The pose-database bake does not call this: PoseExtractor measures every contact bone itself
    /// with the measured-mode thresholds, so a clip in Tags mode still bakes measured contact flags.
    /// </remarks>
    public bool TryDetectSliceContacts(AnnotatedAnimationClip clip, out bool[] contacts, out string error)
    {
        contacts = Array.Empty<bool>();
        error = null;

        if (clip == null)
        {
            error = "No clip.";
            return false;
        }

        return contactSource == ContactSource.Tags
            ? TryReadTaggedContacts(clip, out contacts, out error)
            : TryMeasureContacts(clip, out contacts, out error);
    }

    /// <summary>
    /// <see cref="TryDetectSliceContacts"/> laid out over the <em>whole clip</em>: index
    /// <c>frame * 2</c> is left, <c>+ 1</c> right, false outside the slice.
    /// </summary>
    public bool TryGetClipContacts(AnnotatedAnimationClip clip, out bool[] contacts, out string error)
    {
        contacts = Array.Empty<bool>();
        if (!TryDetectSliceContacts(clip, out var sliceContacts, out error)) return false;

        contacts = ToClipLayout(clip, sliceContacts);
        return true;
    }

    /// <summary>
    /// Replaces <see cref="footfalls"/> with the ones detected in the clip, and reports the contact
    /// flags they came from so a caller can show what was actually measured.
    /// </summary>
    /// <param name="clip">The clip to read. Only its <c>[startFrame, endFrame)</c> slice is used.</param>
    /// <param name="contacts">
    /// The flags the footfalls were detected from, per frame of the <em>whole clip</em>:
    /// index <c>frame * 2</c> is left, <c>+ 1</c> right, false outside the slice.
    /// </param>
    /// <param name="error">Why detection could not run.</param>
    public bool TryDetect(AnnotatedAnimationClip clip, out bool[] contacts, out string error)
    {
        contacts = Array.Empty<bool>();
        if (!TryDetectSliceContacts(clip, out var sliceContacts, out error)) return false;

        var frameCount = clip.FrameCount;
        var detected = GaitPhase.FootfallsFromContacts(sliceContacts, frameCount);

        // Detection reads only the slice - that is what a trim is for - but reports in clip frames,
        // which is the space the anchors are stored and drawn in.
        var startFrame = clip.startFrame;
        footfalls = new List<GaitPhase.Footfall>(detected.Count);
        foreach (var footfall in detected)
        {
            footfalls.Add(new GaitPhase.Footfall(footfall.frame + startFrame, footfall.foot));
        }

        contacts = ToClipLayout(clip, sliceContacts);
        return true;
    }

    private static bool[] ToClipLayout(AnnotatedAnimationClip clip, bool[] sliceContacts)
    {
        var contacts = new bool[((SkeletonAnimation)clip).FrameCount * 2];
        Array.Copy(sliceContacts, 0, contacts, clip.startFrame * 2, sliceContacts.Length);
        return contacts;
    }

    private bool TryMeasureContacts(AnnotatedAnimationClip clip, out bool[] contacts, out string error)
    {
        contacts = Array.Empty<bool>();

        var skeleton = clip.Skeleton;
        if (skeleton == null)
        {
            error = "The clip has no resolvable skeleton.";
            return false;
        }

        if (!TryResolveContactBone(skeleton, leftContactBoneName, left: true, out var leftBone,
                out error) ||
            !TryResolveContactBone(skeleton, rightContactBoneName, left: false, out var rightBone,
                out error))
        {
            return false;
        }

        var frameCount = clip.FrameCount;
        if (!HasEnoughFrames(frameCount, out error)) return false;

        contacts = GaitMeasure.Contacts(clip, skeleton, leftBone, rightBone, clip.startFrame,
            frameCount, contactVelocityThreshold, contactHeightTolerance, smoothingRadius);
        return true;
    }

    private bool TryReadTaggedContacts(AnnotatedAnimationClip clip, out bool[] contacts,
        out string error)
    {
        contacts = Array.Empty<bool>();

        if (!clip.TryGetComponent<AnimationTagComponent>(out var tags))
        {
            error = "The clip has no AnimationTagComponent to read contact tags from.";
            return false;
        }

        // An empty query matches every frame, which would read as a foot that never lifts.
        if (leftContactQuery == null || leftContactQuery.IsEmpty)
        {
            error = "The left contact query is empty; give it the left foot's contact tags.";
            return false;
        }

        if (rightContactQuery == null || rightContactQuery.IsEmpty)
        {
            error = "The right contact query is empty; give it the right foot's contact tags.";
            return false;
        }

        var frameCount = clip.FrameCount;
        if (!HasEnoughFrames(frameCount, out error)) return false;

        var firstFrame = clip.startFrame;
        var endFrame = firstFrame + frameCount;
        var left = AnimationTagging.MatchingFrames(tags.channels, leftContactQuery, firstFrame, endFrame);
        var right = AnimationTagging.MatchingFrames(tags.channels, rightContactQuery, firstFrame, endFrame);

        contacts = new bool[frameCount * 2];
        for (var frame = 0; frame < frameCount; frame++)
        {
            contacts[frame * 2] = left[frame];
            contacts[frame * 2 + 1] = right[frame];
        }

        return true;
    }

    private static bool HasEnoughFrames(int frameCount, out string error)
    {
        error = frameCount < 2
            ? $"The clip's frame range holds {frameCount} frames; at least 2 are needed."
            : null;
        return error == null;
    }

    /// <summary>The bone whose speed decides a foot's contact, by name or by convention.</summary>
    private static bool TryResolveContactBone(Skeleton skeleton, string boneName, bool left,
        out int index, out string error)
    {
        error = null;

        if (!string.IsNullOrEmpty(boneName))
        {
            index = skeleton.IndexOfName(boneName);
            if (index >= 0) return true;

            error = $"The clip's rig has no bone named '{boneName}'.";
            return false;
        }

        if (BoneNameConventions.TryFindContactBone(skeleton, left, out index)) return true;

        // Falling back to bone 0 would silently threshold the root's speed and produce a phase that
        // is confidently wrong, which is worse than refusing.
        error = $"No {(left ? "left" : "right")} contact bone found by name. Name one explicitly.";
        return false;
    }
}
}
