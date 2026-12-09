using System;
using System.Collections.Generic;
using System.IO;
using AnimationTools;
using UnityEngine;
using SkeletonBone = AnimationTools.SkeletonBone;

namespace MotionField
{
/// <summary>
/// Everything a motion field needs: which animations form the database, and the hyperparameters
/// used to train and run the value function over it.
/// </summary>
/// <remarks>
/// Produces its own .posedb through <see cref="IPoseSetSource"/> and carries no matching features:
/// a motion field searches on full-body pose and velocity. See
/// openwiki/motion-field/config-and-training.md.
/// </remarks>
[CreateAssetMenu(fileName = "MotionFieldConfig", menuName = "MotionField/MotionFieldConfig")]
public class MotionFieldConfig : ScriptableObject, IPoseSetSource
{
    [Header("Animation Database")]
    [Tooltip("Clips forming the motion field.")]
    public List<AnnotatedAnimationClip> animationClips = new();

    [Tooltip("The pose skeleton: root must be the rig's root bone, identical to each clip's " +
             "skeleton. Index 0 is that root bone.")]
    [SerializeField] private Skeleton skeleton = new();

    [Tooltip("Foot speed below which a toe counts as planted.")]
    public float contactVelocityThreshold = 0.15f;

    [Tooltip("Bones whose contact the database flags, one channel each, in this order. Empty means " +
             "no contact channels.")]
    public List<SkeletonBone> contactBones = new();

    [Tooltip("Also bake every clip mirrored left-to-right, doubling the database.")]
    public bool mirrorClips;

    [Header("Motion Field")]
    [Tooltip("Neighbours considered per step. Also the number of candidate actions, since each " +
             "action emphasises one neighbour.")]
    [Min(2)] public int kNeighbors = 15;

    [Tooltip("Per-step pull back toward the nearest database state. Stops the field drifting into " +
             "regions it has no data for; too high and it just replays the database.")]
    [Range(0f, 1f)] public float tugRatio = 0.1f;

    [Tooltip("Overall weight on the joint-position half of the similarity metric. Per-bone " +
             "weights multiply on top of this. The defaults put roughly three quarters of the " +
             "distance on positions, matching the reference implementation -- a velocity-dominated " +
             "metric matches states that merely move alike, pose ignored, which is how the field " +
             "wanders into idle poses mid-stride.")]
    public float posWeight = 1.0f;

    [Tooltip("Overall weight on the joint-velocity half of the similarity metric (velocities are " +
             "m/s, so raw magnitudes run several times the position half's metres -- 0.06 is what " +
             "lands the measured split near 75/25 on this data). Per-bone weights multiply on top " +
             "of this.")]
    public float velWeight = 0.06f;

    [Tooltip("Reward bonus for actions that land in moving states -- the reference " +
             "implementation's state_score * factor term. At 0 every reward is <= 0 and an idle " +
             "pose that faces the goal scores a perfect zero forever, so the policy freezes into " +
             "it. Changing this needs a retrain.")]
    [Min(0f)] public float locomotionFactor = 1.0f;

    [Tooltip("Root speed, m/s, at which a database state counts as fully moving. The locomotion " +
             "score ramps linearly from 0 below it.")]
    [Min(0.01f)] public float locomotionSpeedThreshold = 0.5f;

    [Tooltip("Penalty weight on moving anywhere but toward the goal. The heading term alone only " +
             "asks the character to face the goal, so a strafe that faces it scores perfectly. " +
             "Per radian of gap between travel direction and goal, gated off below " +
             "locomotionSpeedThreshold. Changing this needs a retrain.")]
    [Min(0f)] public float travelFactor = 0.5f;

    [Tooltip("Penalty weight on the gap between the arrival state's ground speed and the requested " +
             "speed, per m/s. A request below locomotionSpeedThreshold also fades out the " +
             "locomotion bonus, so asking to stand is not paid for moving. Changing this needs a " +
             "retrain.")]
    [Min(0f)] public float speedFactor = 1.0f;

    /// <summary>
    /// Per-joint emphasis in the similarity metric, keyed by skeleton joint name.
    /// </summary>
    /// <remarks>
    /// Sparse: joints absent from the list weigh 1. <c>MotionFieldConfigEditor</c> draws it as the
    /// skeleton hierarchy.
    /// </remarks>
    [HideInInspector] public List<BoneWeight> boneWeights = new();

    /// <summary>
    /// How much one joint counts toward the k-NN distance.
    /// </summary>
    /// <remarks>
    /// Keyed by <see cref="name"/> rather than index, so a joint that moves in the hierarchy keeps
    /// its weight; Python resolves it by name.
    /// </remarks>
    [Serializable]
    public struct BoneWeight
    {
        [Tooltip("Skeleton joint name, as it appears in this config's skeleton.")]
        public string name;

        [Tooltip("Scales this joint's position contribution to the distance.")] [Min(0f)]
        public float position;

        [Tooltip("Scales this joint's velocity contribution to the distance.")] [Min(0f)]
        public float velocity;

        public BoneWeight(string name, float position = 1f, float velocity = 1f)
        {
            this.name = name;
            this.position = position;
            this.velocity = velocity;
        }

        public bool IsNeutral => Mathf.Approximately(position, 1f) && Mathf.Approximately(velocity, 1f);
    }

    /// <summary>This joint's weight, or a neutral one when the list does not mention it.</summary>
    public BoneWeight GetBoneWeight(string jointName)
    {
        for (var i = 0; i < boneWeights.Count; i++)
        {
            if (boneWeights[i].name == jointName) return boneWeights[i];
        }

        return new BoneWeight(jointName);
    }

    /// <summary>
    /// Store a joint's weight, dropping the entry again once it is back at 1/1 so the asset does
    /// not accumulate rows that say nothing.
    /// </summary>
    public void SetBoneWeight(BoneWeight weight)
    {
        var existing = boneWeights.FindIndex(w => w.name == weight.name);

        if (weight.IsNeutral)
        {
            if (existing >= 0) boneWeights.RemoveAt(existing);
            return;
        }

        if (existing >= 0) boneWeights[existing] = weight;
        else boneWeights.Add(weight);
    }

    /// <summary>True when at least one joint is weighted away from 1.</summary>
    public bool HasBoneWeights
    {
        get
        {
            for (var i = 0; i < boneWeights.Count; i++)
            {
                if (!boneWeights[i].IsNeutral) return true;
            }

            return false;
        }
    }

    [Header("Training")]
    [Tooltip("Goal headings the value function is fitted over, spanning a full turn.")]
    [Min(3)] public int thetaCount = 17;

    [Tooltip("Requested speeds the value function is fitted over, evenly spaced from Min Target " +
             "Speed to Max Target Speed. Each one is a separate value-function slice, so the file " +
             "size and the value-iteration time grow linearly with this.")]
    [Min(1)] public int speedCount = 5;

    [Tooltip("Slowest requested speed fitted, in m/s. 0 lets a control input ask the character to stand.")]
    [Min(0f)] public float minTargetSpeed = 0f;

    [Tooltip("Fastest requested speed fitted, in m/s. A faster request is answered as this one.")]
    [Min(0f)] public float maxTargetSpeed = 2f;

    [Tooltip("Maximum Bellman iterations. Training stops early once the residual settles.")]
    [Min(1)] public int epochs = 300;

    [Tooltip("Discount factor. 0.99 gives roughly a 100-frame planning horizon.")]
    [Range(0.5f, 0.9999f)] public float gamma = 0.99f;

    public enum ComputeDevice { Auto, Cuda, Cpu }

    [Tooltip("Auto prefers CUDA when torch reports it available.")]
    public ComputeDevice device = ComputeDevice.Auto;

    [Tooltip("Seed of the default value function loaded by the stage unless a benchmark picks " +
             "another seed. Every value function's file name carries its seed.")]
    public int seed = 42;

    [Tooltip("Seeds fitted together by 'Train All Seeds' in the inspector, sharing one " +
             "transition-table precompute. Each seed writes its own .s<seed>.mffield.npz.")]
    public List<int> trainingSeeds = new() { 42, 43, 44 };

    [Tooltip("Queries per batched k-NN chunk. Bounds VRAM; lower it if training runs out of memory.")]
    [Min(1)] public int knnChunk = 64;

    [Tooltip("Database states integrated per precompute chunk. Bounds host RAM.")]
    [Min(1)] public int stateChunk = 512;

    public enum UmapFeatures
    {
        /// <summary>Joint positions only: a pose manifold, velocity carried by the edges.</summary>
        PositionOnly,

        /// <summary>The whole similarity feature, i.e. a phase space.</summary>
        PositionAndVelocity
    }

    [Header("Debug Visualization")]
    [Tooltip("What UMAP projects. PositionOnly lays the cloud out as a pose manifold, so a state's " +
             "velocity is the edge to the next frame's point. PositionAndVelocity projects the " +
             "whole similarity feature, where one pose held at two speeds lands in two places.")]
    public UmapFeatures umapFeatures = UmapFeatures.PositionOnly;

    [Tooltip("UMAP neighbourhood size. Larger values favour the global shape of the field over " +
             "local detail; 80 matches the reference notebook.")]
    [Min(2)] public int umapNeighbors = 80;

    [Tooltip("How tightly UMAP is allowed to pack points. Lower separates clusters more sharply.")]
    [Range(0f, 1f)] public float umapMinDist = 0.1f;

    [Tooltip("Embedding dimensions. 3 draws a volume in the scene; 2 flattens it to a plane.")]
    [Range(2, 3)] public int umapComponents = 3;

    [Tooltip("UMAP is stochastic. A fixed seed keeps the picture stable between rebuilds so a " +
             "change on screen means a change in the data.")]
    public int umapSeed = 42;

    private PoseSet _poseSet;

    // --- IPoseSetSource ---------------------------------------------------------------------

    public List<AnnotatedAnimationClip> AnimationClips => animationClips;
    public float ContactVelocityThreshold => contactVelocityThreshold;
    public IReadOnlyList<string> ContactBoneNames => ContactBoneSources.NamesOf(contactBones);
    public bool MirrorClips => mirrorClips;

    /// <summary>The pose skeleton: the rig's root bone, identical to each clip's skeleton.</summary>
    public Skeleton Skeleton => skeleton;

    /// <summary>No trajectory features, so every pose is usable.</summary>
    public int MaximumFramesPrediction => 0;

    /// <summary>
    /// Where the database and the trained value function live. A folder of its own rather than
    /// MMDatabases, which the Motion Matching inspector owns and regenerates.
    /// </summary>
    public string GetAssetPath() => PoseSetImporter.GetDatabasePath("MotionFields", name);

    // --- Motion field artefacts -------------------------------------------------------------

    /// <summary>The extracted pose database: one row per frame of the assigned clips.</summary>
    public string GetPoseDatabasePath() => Path.Combine(GetAssetPath(), name + PoseSerializer.FileExtension);

    /// <summary>The trained value function for <see cref="seed"/>, shipped with the player.</summary>
    public string GetValueFunctionPath() => GetValueFunctionPath(seed);

    /// <summary>The value function the training run with <paramref name="trainingSeed"/> writes.</summary>
    public string GetValueFunctionPath(int trainingSeed) =>
        SeededCheckpoint.Path(GetAssetPath(), name, trainingSeed, ValueFunctionExtension);

    /// <summary>
    /// Checks that <see cref="trainingSeeds"/> lists at least one seed with no duplicates.
    /// </summary>
    public bool TryValidateTrainingSeeds(out string error)
    {
        if (trainingSeeds == null || trainingSeeds.Count == 0)
        {
            error = "Add at least one seed to Training Seeds.";
            return false;
        }

        if (new HashSet<int>(trainingSeeds).Count != trainingSeeds.Count)
        {
            error = "Training Seeds lists a seed twice; both runs would write the same value function.";
            return false;
        }

        error = null;
        return true;
    }

    /// <summary>
    /// Where value functions trained before checkpoints carried a seed were written. Only read to
    /// name the file in the error a missing seeded one raises.
    /// </summary>
    public string GetUnseededValueFunctionPath() => Path.Combine(GetAssetPath(), name + ValueFunctionExtension);

    private const string ValueFunctionExtension = ".mffield.npz";

    /// <summary>
    /// UMAP projection of the database, read by <see cref="MotionFieldVisualizer"/>. Debug-only, so
    /// it is safe to delete; the visualizer just draws nothing without it.
    /// </summary>
    public string GetEmbeddingPath() => Path.Combine(GetAssetPath(), name + ".mfembed.npz");

    // --- Build state ------------------------------------------------------------------------

    /// <summary>
    /// Whether the pose database on disk was extracted from the config as it now stands.
    /// </summary>
    /// <remarks>
    /// Set by Generate Pose Database and cleared by any inspector edit, since the change check cannot
    /// tell which field moved. Defaults true so an asset without the field does not demand a
    /// rebuild; a never-generated config is detected by the missing <c>.posedb</c>, not this flag.
    /// </remarks>
    [HideInInspector] public bool hasPoseDatabase = true;

    /// <summary>
    /// Whether the value function on disk was trained on the config as it now stands. Cleared by an
    /// edit and by regenerating the database, since extraction renumbers every state the value
    /// function indexes. See <see cref="hasPoseDatabase"/> for why it starts true.
    /// </summary>
    [HideInInspector] public bool hasTrained = true;

    /// <summary>
    /// <see cref="umapFeatures"/> as the literal <c>motion_field.embedding.compute_embedding</c>
    /// expects.
    /// </summary>
    public string UmapFeatureModeName =>
        umapFeatures == UmapFeatures.PositionOnly ? "position" : "full";

    public string DeviceName => device switch
    {
        ComputeDevice.Cuda => "cuda",
        ComputeDevice.Cpu => "cpu",
        _ => "auto"
    };

    // --- Pose database ----------------------------------------------------------------------

    /// <summary>
    /// Checks that this config can produce a pose database: a skeleton, at least one clip, and
    /// every clip's skeleton being structurally identical to this one. Returns false with a message
    /// suitable for an Inspector HelpBox. Loads every clip, so never call it per repaint.
    /// </summary>
    public bool TryValidate(out string error) => PoseSetImporter.TryValidate(this, out error);

    /// <summary>Null when <see cref="TryValidate"/> fails; the config's inspector reports why.</summary>
    public PoseSet GetOrImportPoseSet() => _poseSet ??= PoseSetImporter.GetOrImport(this);

    /// <summary>Extract the pose database from the animation clips, in memory.</summary>
    public void ImportPoseSet() => _poseSet = PoseSetImporter.Import(this);

    /// <summary>Drop the cached pose set so the next access re-reads it from disk.</summary>
    public void InvalidatePoseSet()
    {
        _poseSet = null;
    }

    /// <summary>
    /// This config's own pose skeleton, which the similarity metric is computed over. False when
    /// no skeleton has been assigned.
    /// </summary>
    public bool TryGetDatabaseSkeleton(out Skeleton result)
    {
        result = skeleton;
        return skeleton != null && skeleton.IsSet;
    }
}
}
