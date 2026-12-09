using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace AnimationTools.Editor
{
    /// <summary>
    /// Evaluates a <see cref="SignalPlotSeries"/> across every whole-clip frame of a
    /// <see cref="SkeletonAnimation"/>.
    /// </summary>
    public static class SignalPlotEvaluator
    {
        private const float RadToDeg = 180f / math.PI;

        public static string UnitFor(PlotQuantity quantity) => quantity switch
        {
            PlotQuantity.Position => "m",
            PlotQuantity.Velocity => "m/s",
            PlotQuantity.Rotation => "°",
            PlotQuantity.AngularVelocity => "°/s",
            _ => string.Empty
        };

        /// <summary>Returns the unit shared by every visible series, or empty when units are mixed.</summary>
        public static string SharedUnit(IReadOnlyList<SignalPlotSeries> series)
        {
            if (series == null) return string.Empty;

            string unit = null;
            foreach (var item in series)
            {
                if (item == null || !item.visible) continue;

                var itemUnit = UnitFor(item.quantity);
                if (unit == null) unit = itemUnit;
                else if (unit != itemUnit) return string.Empty;
            }

            return unit ?? string.Empty;
        }

        /// <summary>
        /// Evaluates <paramref name="series"/> over every clip frame (ignoring any slice trim).
        /// </summary>
        public static bool TryEvaluate(SkeletonAnimation clip, SignalPlotSeries series,
            out float[] values, out string error)
        {
            values = null;
            error = null;

            if (clip == null || !clip.HasClip)
            {
                error = "No animation clip.";
                return false;
            }

            if (series == null)
            {
                error = "No series.";
                return false;
            }

            if (!clip.TryValidate(out var validationError))
            {
                error = validationError;
                return false;
            }

            var dt = clip.FrameTime > 0f ? clip.FrameTime : 1f / 30f;
            return TryEvaluate(clip.PoseSequence, dt, clip.Skeleton, series, out values, out error);
        }

        /// <summary>Evaluates <paramref name="series"/> over every frame of a baked pose sequence.</summary>
        public static bool TryEvaluate(PoseSequence sequence, float dt, Skeleton skeleton,
            SignalPlotSeries series, out float[] values, out string error)
        {
            values = null;
            error = null;

            if (sequence == null || sequence.FrameCount <= 0)
            {
                error = "Clip has no frames.";
                return false;
            }

            if (skeleton == null || !skeleton.IsSet)
            {
                error = "Clip has no skeleton.";
                return false;
            }

            if (series == null)
            {
                error = "No series.";
                return false;
            }

            var frameCount = sequence.FrameCount;
            var skeletonData = skeleton.GetSkeletonData();
            if (dt <= 0f) dt = 1f / 30f;

            var boneIndex = 0;
            if (series.target == PlotTarget.Bone)
            {
                boneIndex = FindBoneIndex(skeleton, series.boneName);
                if (boneIndex < 0)
                {
                    error = string.IsNullOrEmpty(series.boneName)
                        ? "Pick a bone."
                        : $"Bone \"{series.boneName}\" not on this skeleton.";
                    return false;
                }
            }

            var needsFrame = series.target == PlotTarget.SimulationFrame ||
                             series.space == PlotSpace.CharacterFrame;
            var frameDef = needsFrame ? SimulationFrameDef.Default(skeleton) : default;

            values = series.target == PlotTarget.SimulationFrame
                ? EvaluateSimulationFrame(sequence, skeletonData, frameDef, series, frameCount, dt)
                : EvaluateBone(sequence, skeletonData, frameDef, boneIndex, series, frameCount, dt);

            return true;
        }

        public static int FindBoneIndex(Skeleton skeleton, string boneName)
        {
            if (skeleton == null || !skeleton.IsSet || string.IsNullOrEmpty(boneName)) return -1;

            for (var i = 0; i < skeleton.BoneCount; i++)
            {
                if (string.Equals(skeleton.GetBone(i).Name, boneName, StringComparison.Ordinal))
                {
                    return i;
                }
            }

            return -1;
        }

        private static float[] EvaluateSimulationFrame(PoseSequence clip, in SkeletonData skeleton,
            in SimulationFrameDef frameDef, SignalPlotSeries series, int frameCount, float dt)
        {
            var positions = new float3[frameCount];
            var rotations = new quaternion[frameCount];
            for (var f = 0; f < frameCount; f++)
            {
                SimulationFrame.Compute(clip.GetFrame(f), skeleton, frameDef, out positions[f], out rotations[f]);
            }

            var values = new float[frameCount];
            switch (series.quantity)
            {
                case PlotQuantity.Position:
                    for (var f = 0; f < frameCount; f++)
                    {
                        values[f] = ExtractVectorChannel(positions[f], series.channel);
                    }
                    break;

                case PlotQuantity.Velocity:
                    for (var f = 0; f < frameCount; f++)
                    {
                        var vel = CentralDifference(positions, f, dt);
                        if (series.space == PlotSpace.CharacterFrame)
                        {
                            vel = math.mul(math.inverse(rotations[f]), vel);
                        }
                        values[f] = ExtractVectorChannel(vel, series.channel);
                    }
                    break;

                case PlotQuantity.Rotation:
                    for (var f = 0; f < frameCount; f++)
                    {
                        values[f] = SimulationFrame.Yaw(rotations[f]) * RadToDeg;
                    }
                    if (series.unwrapAngles) UnwrapDegrees(values);
                    break;

                case PlotQuantity.AngularVelocity:
                    var yaws = new float[frameCount];
                    for (var f = 0; f < frameCount; f++) yaws[f] = SimulationFrame.Yaw(rotations[f]);

                    for (var f = 0; f < frameCount; f++)
                    {
                        if (frameCount < 2) { values[f] = 0f; continue; }

                        var prev = math.max(0, f - 1);
                        var next = math.min(frameCount - 1, f + 1);
                        var stepDt = (next - prev) * dt;
                        values[f] = SimulationFrame.SignedYawDelta(yaws[prev], yaws[next]) * RadToDeg / stepDt;
                    }
                    break;
            }

            return values;
        }

        private static float[] EvaluateBone(PoseSequence clip, in SkeletonData skeleton,
            in SimulationFrameDef frameDef, int boneIndex, SignalPlotSeries series, int frameCount, float dt)
        {
            var values = new float[frameCount];

            if (series.quantity is PlotQuantity.Position or PlotQuantity.Velocity)
            {
                var positions = new float3[frameCount];
                quaternion[] frameRots = series.space == PlotSpace.CharacterFrame ? new quaternion[frameCount] : null;

                for (var f = 0; f < frameCount; f++)
                {
                    var pose = clip.GetFrame(f);
                    if (series.space == PlotSpace.Local)
                    {
                        positions[f] = boneIndex == 0 ? pose.Positions[0] : skeleton.RestLocalPositions[boneIndex];
                    }
                    else
                    {
                        var worldPos = skeleton.CharacterSpacePosition(pose, boneIndex);
                        if (series.space == PlotSpace.CharacterFrame)
                        {
                            SimulationFrame.Compute(pose, skeleton, frameDef, out var framePos, out var frameRot);
                            frameRots[f] = frameRot;
                            // Velocity differentiates world positions first, then projects into frame space
                            // so frame rotation does not masquerade as bone translation.
                            positions[f] = series.quantity == PlotQuantity.Position
                                ? SimulationFrame.ToFrameLocal(worldPos, framePos, frameRot)
                                : worldPos;
                        }
                        else
                        {
                            positions[f] = worldPos;
                        }
                    }
                }

                if (series.quantity == PlotQuantity.Position)
                {
                    for (var f = 0; f < frameCount; f++)
                    {
                        values[f] = ExtractVectorChannel(positions[f], series.channel);
                    }
                }
                else
                {
                    for (var f = 0; f < frameCount; f++)
                    {
                        var vel = CentralDifference(positions, f, dt);
                        if (frameRots != null) vel = math.mul(math.inverse(frameRots[f]), vel);
                        values[f] = ExtractVectorChannel(vel, series.channel);
                    }
                }

                return values;
            }

            var rotations = new quaternion[frameCount];
            for (var f = 0; f < frameCount; f++)
            {
                var pose = clip.GetFrame(f);
                if (series.space == PlotSpace.Local)
                {
                    rotations[f] = pose.Rotations[boneIndex];
                }
                else
                {
                    var worldRot = skeleton.CharacterSpaceRotation(pose, boneIndex);
                    if (series.space == PlotSpace.CharacterFrame)
                    {
                        SimulationFrame.Compute(pose, skeleton, frameDef, out _, out var frameRot);
                        rotations[f] = SimulationFrame.ToFrameLocal(worldRot, frameRot);
                    }
                    else
                    {
                        rotations[f] = worldRot;
                    }
                }
            }

            if (series.quantity == PlotQuantity.Rotation)
            {
                for (var f = 0; f < frameCount; f++)
                {
                    values[f] = ExtractEulerChannelDegrees(rotations[f], series.channel);
                }

                if (series.unwrapAngles) UnwrapDegrees(values);
            }
            else
            {
                for (var f = 0; f < frameCount; f++)
                {
                    if (frameCount < 2) { values[f] = 0f; continue; }

                    var prev = math.max(0, f - 1);
                    var next = math.min(frameCount - 1, f + 1);
                    var stepDt = (next - prev) * dt;
                    var omegaDeg = AngularVelocityDegrees(rotations[prev], rotations[next], stepDt,
                        series.space == PlotSpace.Local);
                    values[f] = ExtractAngularChannel(omegaDeg, series.channel);
                }
            }

            return values;
        }

        private static float3 CentralDifference(float3[] samples, int index, float dt)
        {
            if (samples.Length < 2) return float3.zero;

            var prev = math.max(0, index - 1);
            var next = math.min(samples.Length - 1, index + 1);
            return (samples[next] - samples[prev]) / ((next - prev) * dt);
        }

        /// <summary>
        /// Shortest-arc angular velocity in degrees per second between <paramref name="from"/> and
        /// <paramref name="to"/>.
        /// </summary>
        public static float3 AngularVelocityDegrees(quaternion from, quaternion to, float dt, bool inLocalFrame)
        {
            if (dt <= 0f) return float3.zero;

            var delta = inLocalFrame
                ? math.mul(math.inverse(from), to)
                : math.mul(to, math.inverse(from));

            // Keep the positive-w hemisphere so the axis-angle never takes the long way round.
            if (delta.value.w < 0f) delta.value = -delta.value;

            var v = delta.value.xyz;
            var sinHalf = math.length(v);
            if (sinHalf < 1e-6f) return float3.zero;

            var angleRad = 2f * math.atan2(sinHalf, delta.value.w);
            return (v / sinHalf) * (angleRad * RadToDeg / dt);
        }

        private static float ExtractVectorChannel(float3 v, PlotChannel channel) => channel switch
        {
            PlotChannel.X => v.x,
            PlotChannel.Y => v.y,
            PlotChannel.Z => v.z,
            PlotChannel.Horizontal => math.length(new float2(v.x, v.z)),
            PlotChannel.Magnitude => math.length(v),
            _ => v.y
        };

        private static float ExtractEulerChannelDegrees(quaternion q, PlotChannel channel)
        {
            var euler = ((Quaternion)q).eulerAngles;
            var raw = channel switch
            {
                PlotChannel.Pitch => euler.x,
                PlotChannel.Yaw => euler.y,
                PlotChannel.Roll => euler.z,
                _ => euler.y
            };
            return WrapSignedDegrees(raw);
        }

        private static float ExtractAngularChannel(float3 omegaDeg, PlotChannel channel) => channel switch
        {
            PlotChannel.Pitch => omegaDeg.x,
            PlotChannel.Yaw => omegaDeg.y,
            PlotChannel.Roll => omegaDeg.z,
            PlotChannel.Magnitude => math.length(omegaDeg),
            _ => omegaDeg.y
        };

        /// <summary>Wraps an angle in degrees into <c>(-180, 180]</c>.</summary>
        public static float WrapSignedDegrees(float degrees)
        {
            var wrapped = Mathf.Repeat(degrees + 180f, 360f) - 180f;
            return wrapped <= -180f ? 180f : wrapped;
        }

        /// <summary>Removes 360° jumps in place so a continuous turn reads as a smooth ramp.</summary>
        public static void UnwrapDegrees(float[] degrees)
        {
            if (degrees == null || degrees.Length < 2) return;

            var offset = 0f;
            var previousRaw = degrees[0];
            for (var i = 1; i < degrees.Length; i++)
            {
                var raw = degrees[i];
                var step = raw - previousRaw;
                if (step > 180f) offset -= 360f;
                else if (step < -180f) offset += 360f;

                previousRaw = raw;
                degrees[i] = raw + offset;
            }
        }
    }
}
