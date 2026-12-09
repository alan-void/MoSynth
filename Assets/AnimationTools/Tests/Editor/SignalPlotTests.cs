using System.Collections.Generic;
using AnimationTools.Editor;
using NUnit.Framework;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;

namespace AnimationTools.Tests
{
    public class SignalPlotTests
    {
        private const float AngleTolerance = 1e-2f;
        private const float LinearTolerance = 1e-3f;

        private GameObject _rig;
        private PoseSequence _sequence;

        [TearDown]
        public void TearDown()
        {
            _sequence?.Dispose();
            _sequence = null;
            if (_rig != null) Object.DestroyImmediate(_rig);
        }

        private (PoseSequence sequence, Skeleton skeleton, float dt) BuildLinearAndTurningSequence(
            int frames = 10, float fps = 10f)
        {
            _rig = new GameObject("PlotTestRig");
            var hips = new GameObject("Hips").transform;
            hips.SetParent(_rig.transform, false);
            hips.localPosition = Vector3.zero;
            hips.localRotation = Quaternion.identity;

            var foot = new GameObject("LeftFoot").transform;
            foot.SetParent(hips, false);
            foot.localPosition = new Vector3(0f, -0.5f, 0.2f);
            foot.localRotation = Quaternion.identity;

            var skeleton = new Skeleton(hips);
            var layout = PoseLayout.CreateFullPose(skeleton, false, false);
            _sequence = PoseSequence.Allocate(layout, frames, Allocator.Temp);
            var dt = 1f / fps;

            // Rotate smoothly across the +/-180 deg wrap (150 -> 240 deg) while moving along +Z at 2 m/s.
            for (var f = 0; f < frames; f++)
            {
                var pose = _sequence.GetFrame(f);
                var positions = pose.Positions;
                var rotations = pose.Rotations;
                var t = f * dt;
                positions[0] = new float3(0f, 1f, 2f * t);
                positions[1] = new float3(0f, -0.5f, 0.2f);
                rotations[0] = quaternion.RotateY(math.radians(150f + 10f * f));
                rotations[1] = quaternion.identity;
            }

            return (_sequence, skeleton, dt);
        }

        [Test]
        public void EvaluatesWorldAndCharacterFrameFootPosition()
        {
            var (sequence, skeleton, dt) = BuildLinearAndTurningSequence();

            var worldY = new SignalPlotSeries(PlotTarget.Bone, "LeftFoot", PlotSpace.World,
                PlotQuantity.Position, PlotChannel.Y, Color.cyan);
            Assert.IsTrue(SignalPlotEvaluator.TryEvaluate(sequence, dt, skeleton, worldY, out var ys, out var error), error);
            Assert.AreEqual(sequence.FrameCount, ys.Length);
            Assert.AreEqual(0.5f, ys[0], LinearTolerance);
            Assert.AreEqual(0.5f, ys[5], LinearTolerance);

            var frameZ = new SignalPlotSeries(PlotTarget.Bone, "LeftFoot", PlotSpace.CharacterFrame,
                PlotQuantity.Position, PlotChannel.Z, Color.cyan);
            Assert.IsTrue(SignalPlotEvaluator.TryEvaluate(sequence, dt, skeleton, frameZ, out var zs, out error), error);
            // Foot sits at local (0, -0.5, 0.2) under Hips, so character-frame Z is constant 0.2m regardless of yaw.
            for (var f = 0; f < zs.Length; f++)
            {
                Assert.AreEqual(0.2f, zs[f], LinearTolerance, $"frame {f}");
            }
        }

        [Test]
        public void EvaluatesRootGroundVelocityAndUnwrappedYawAcrossWrap()
        {
            var (sequence, skeleton, dt) = BuildLinearAndTurningSequence(frames: 10, fps: 10f);

            var speed = new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty, PlotSpace.World,
                PlotQuantity.Velocity, PlotChannel.Horizontal, Color.green);
            Assert.IsTrue(SignalPlotEvaluator.TryEvaluate(sequence, dt, skeleton, speed, out var speeds, out var error), error);
            Assert.AreEqual(2f, speeds[4], LinearTolerance);

            var yawUnwrapped = new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty, PlotSpace.World,
                PlotQuantity.Rotation, PlotChannel.Yaw, Color.yellow, unwrapAngles: true);
            Assert.IsTrue(SignalPlotEvaluator.TryEvaluate(sequence, dt, skeleton, yawUnwrapped, out var yaws, out error), error);
            // Frame 0 is 150 deg, frame 6 is 210 deg (past the 180 deg wrap without jumping to -150).
            Assert.AreEqual(150f, yaws[0], AngleTolerance);
            Assert.AreEqual(210f, yaws[6], AngleTolerance);

            var yawRate = new SignalPlotSeries(PlotTarget.SimulationFrame, string.Empty, PlotSpace.World,
                PlotQuantity.AngularVelocity, PlotChannel.Yaw, Color.magenta);
            Assert.IsTrue(SignalPlotEvaluator.TryEvaluate(sequence, dt, skeleton, yawRate, out var rates, out error), error);
            // 10 deg/frame at 10 fps = 100 deg/s across the 180 deg boundary with no wrap spike.
            for (var f = 1; f < rates.Length - 1; f++)
            {
                Assert.AreEqual(100f, rates[f], AngleTolerance, $"frame {f}");
            }
        }

        [Test]
        public void MissingBoneReturnsCleanError()
        {
            var (sequence, skeleton, dt) = BuildLinearAndTurningSequence();
            var missing = new SignalPlotSeries(PlotTarget.Bone, "NoSuchBone", PlotSpace.World,
                PlotQuantity.Position, PlotChannel.Z, Color.red);

            Assert.IsFalse(SignalPlotEvaluator.TryEvaluate(sequence, dt, skeleton, missing, out var values, out var error));
            Assert.IsNull(values);
            StringAssert.Contains("NoSuchBone", error);
        }

        [Test]
        public void AngularVelocityHandlesQuaternionDoubleCover()
        {
            var q0 = quaternion.RotateY(math.radians(170f));
            var q1 = quaternion.RotateY(math.radians(-170f));
            var q1Negated = new quaternion(-q1.value);

            var omega = SignalPlotEvaluator.AngularVelocityDegrees(q0, q1, 0.1f, false);
            var omegaNeg = SignalPlotEvaluator.AngularVelocityDegrees(q0, q1Negated, 0.1f, false);

            Assert.AreEqual(200f, omega.y, AngleTolerance);
            Assert.AreEqual(200f, omegaNeg.y, AngleTolerance);
        }

        [Test]
        public void DownsamplerPreservesSingleFrameSpikeWhenZoomedOut()
        {
            var values = new float[1000];
            values[500] = 10f;

            var axis = new ClipTimeAxis();
            axis.Prepare(new Rect(0f, 0f, 100f, 80f), values.Length);
            axis.pixelsPerFrame = 0.1f; // 10 frames per pixel
            axis.scrollFrames = 0f;

            var plotRect = new Rect(0f, 0f, 100f, 80f);
            var points = new List<Vector3>();
            PlotDownsampler.BuildPolyline(values, 0, values.Length - 1, axis, plotRect, 0f, 10f, points);

            Assert.LessOrEqual(points.Count, 202);
            var minYSeen = float.PositiveInfinity;
            foreach (var p in points)
            {
                if (p.y < minYSeen) minYSeen = p.y;
            }
            // Value 10 maps to plotRect.yMin = 0f; the single-frame spike must survive downsampling.
            Assert.AreEqual(0f, minYSeen, 1e-3f);
        }

        [Test]
        public void NiceTicksAndFlatRangePaddingStayValid()
        {
            var flat = new[] { 3f, 3f, 3f };
            Assert.IsTrue(PlotDownsampler.TryComputeRange(new[] { flat }, new[] { true }, 0, 2,
                out var min, out var max));
            Assert.Less(min, 3f);
            Assert.Greater(max, 3f);

            var ticks = new List<float>();
            PlotDownsampler.ComputeNiceTicks(-1.2f, 2.3f, 5, ticks);
            Assert.GreaterOrEqual(ticks.Count, 3);
            foreach (var t in ticks)
            {
                Assert.GreaterOrEqual(t, -1.2f);
                Assert.LessOrEqual(t, 2.3f);
            }
        }
    }
}
