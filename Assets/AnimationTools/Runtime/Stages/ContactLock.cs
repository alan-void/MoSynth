using Unity.Mathematics;

namespace AnimationTools
{
/// <summary>
/// Where one contact bone should be in the world this tick: pinned horizontally to the ground-plane
/// point it touched down at while its contact holds, then eased back onto the animation once it lets
/// go. Height always follows the animation.
/// </summary>
/// <remarks>
/// The horizontal output is always the animated xz plus a residual offset; y is never locked so a
/// contact flag rising during heel-strike roll cannot freeze the toe off the floor. See
/// <c>openwiki/animation-tools/root-following.md</c>.
/// </remarks>
public struct ContactLock
{
    private bool _wasInContact;
    private bool _isLocked;
    private float2 _lockXZ;
    private float2 _offsetXZ;
    private float2 _offsetVelocityXZ;

    /// <summary>True while the bone is pinned to its lock point.</summary>
    public bool IsLocked => _isLocked;

    /// <summary>
    /// Advances one tick and returns where the bone should be.
    /// </summary>
    /// <param name="maxLockDistance">
    /// How far, in metres on the ground plane, the animation may pull away from the lock point
    /// before the lock gives up rather than over-stretch the chain. 0 never gives up.
    /// </param>
    /// <param name="releaseHalfLife">Time to close half the gap back to the animation after release.</param>
    public float3 Step(bool contact, float3 animatedPosition, float maxLockDistance, float releaseHalfLife,
        float deltaTime)
    {
        var animatedXZ = animatedPosition.xz;

        // Latch where the bone is shown, not where it is animated, so touching down again while a
        // release is still easing out does not pop.
        if (contact && !_wasInContact)
        {
            _isLocked = true;
            _lockXZ = animatedXZ + _offsetXZ;
        }
        _wasInContact = contact;

        if (_isLocked)
        {
            var strayed = maxLockDistance > 0f && math.distance(animatedXZ, _lockXZ) > maxLockDistance;
            if (contact && !strayed)
            {
                _offsetXZ = _lockXZ - animatedXZ;
                return new float3(_lockXZ.x, animatedPosition.y, _lockXZ.y);
            }

            _isLocked = false;
            _offsetXZ = _lockXZ - animatedXZ;
            _offsetVelocityXZ = float2.zero;
        }

        Spring.DecaySpringDamperImplicit(ref _offsetXZ, ref _offsetVelocityXZ, releaseHalfLife, deltaTime);
        var xz = animatedXZ + _offsetXZ;
        return new float3(xz.x, animatedPosition.y, xz.y);
    }

    /// <summary>Forgets any lock and residual, so the next tick follows the animation exactly.</summary>
    public void Reset() => this = default;
}
}
