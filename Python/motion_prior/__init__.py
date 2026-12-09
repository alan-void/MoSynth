"""
Learned priors over a pose database's motion, used to judge how much synthesized motion looks like
the data it was synthesized from.

Every prior scores one-second windows of ``benchmark.motion_features`` features, conditioned on the
window's travel (sideways speed, forward speed, yaw rate), and answers a *surprise*: higher means
less like the database moving that way. Surprises from different priors are in different units, so
each checkpoint carries its scores on held-out database clips and is read as a percentile of those.

* ``motion_prior.data``        -- database windows, the held-out split, the training sampler
* ``motion_prior.base``        -- the ``MotionPrior`` interface and the registry of kinds
* ``motion_prior.vae``         -- conditional VAE, surprise = negative importance-weighted bound
* ``motion_prior.flow``        -- PCA + conditional normalizing flow, surprise = exact NLL
* ``motion_prior.adversarial`` -- discriminator against corrupted windows, surprise = -logit
* ``motion_prior.diffusion``   -- denoising diffusion model, surprise = SMP's ensemble denoising error
* ``motion_prior.io``          -- ``.prior.pt`` checkpoints
* ``motion_prior.trainer``     -- fits one prior to a database
* ``motion_prior.evaluate``    -- scores a benchmark sweep with one or more checkpoints
"""
