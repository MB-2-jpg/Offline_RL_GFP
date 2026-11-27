"""GFP in a learned latent action space with convex support.

`vae`          the conditional action VAE and its latent box [-c, c]^L
`experiments`  the authors' protocol (gfp_eta.train) run in that box
`toy`          a 2-D check of the premise: flow matching leaks into the convex
               hull of a non-convex action support
"""
