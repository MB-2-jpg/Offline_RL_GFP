# Why latent flow matching did not beat flow matching

**The hypothesis.** GFP's VaBC policy π_ω is flow matching on raw actions. Its
learned velocity averages every straight noise-to-action path through a point.
So when two good actions a₁, a₂ exist at a state, part of the probability mass
lands near (a₁+a₂)/2, an action nobody took.

**The fix that was tried:**
1. Encode actions with a VAE whose prior is N(+x₁, I) for "good" actions and
   N(−x₁, I) for "bad" ones, labelled by the frozen critic.
2. Run flow matching in that latent space.
3. Decode the result.

**The outcome** on `cube-double-play-singletask-task2-v0`, seed 0, the authors'
protocol:

| policy | success rate |
|---|---|
| GFP actor (pretrained here; paper 53.3 ± 8.9) | 46.3 |
| GFP VaBC, raw-action flow (paper 1.8 ± 1.0) | 1.0 |
| **latent flow policy** | **2.7** (evaluations 1, 4, 3) |
| decode z ~ N(+x₁, I), no flow | 0.0 |

The latent policy's 2.7 % against VaBC's 1.0 % is one to four successes in 100
episodes, i.e. noise. Five measured reasons follow, the first being the main
one.

## 1. The averaging bias was not what made VaBC fail on this task

The premise holds in principle. In the 2-D check (`results/data/figures/toy_convex_hull.png`),
raw flow matching put 10.5 % (ring) and 13.9 % (four clusters) of its samples
off the support, against 0.4 % and 2.0 % in the latent box.

On the real task, though, at the 5.4 % of revisited states where the data has
two separated groups of actions (`4_bimodal_states.png`):
- **VaBC landed off the data's support for only 4 % of its samples, less than
  the dataset's own actions (12.5 %).** (`7_off_support.png`)
- **Every policy put its samples on one of the two groups** and ignored the
  other (`8_samples_at_bimodal_states.png`). That is mode *dropping*, not
  averaging.

VaBC's 1 % has another cause. The `play` data is a scripted robot doing
*random* sub-tasks, and at η\* = 0.01 the filter is soft: VaBC imitates about
87 % of each batch (`3_filter.png`), so it learns "do what random play does".
The latent flow is trained with **the same weighted-imitation objective** on
the same data, so it learns the same behaviour, in other coordinates. Only the
actor gets the critic's Q gradient, which is why it alone solves the task.

## 2. The two-Gaussian prior never organised the latent space

If the latent space had split into a "good" half and a "bad" half, the sign of
a code along x₁ would predict its label. It barely does:

| prior strength on the ±x₁ pull | label accuracy | always guessing "bad" | reconstruction R² |
|---|---|---|---|
| β = 0.01 (experiment 2) | 0.69 | 0.65 | 0.98 |
| beta_mean = 1 (fair test) | 0.69 | 0.65 | 0.76 |
| beta_mean = 3 (fair test) | 0.69 | 0.65 | 0.76 |

Pulling harder did not separate the halves. It only made the codes worse
reconstructions (R² from 0.98 to 0.76).

## 3. Because the labels carry almost no signal

"Good" means the dataset action beats the actor's own proposal, Q(s,a) >
Q(s, μ_θ(s,z)). On this task those Q values differ by about 1 part in 150:
actions decoded from the "good" mode get Q = −150.5, from the "bad" mode
−151.3, and dataset actions −151.1 (`5_vae_tests.png`). With 35 % "good" labels
decided by such margins, the labels are close to random given (s, a). No prior,
at any strength, can sort the latent space by a label the inputs don't
determine.

## 4. The latent space costs precision

Decoding adds error that raw flow matching does not have: R² 0.98 at best, 0.76
with a strong prior. Grasping a cube is precise, and an action that is slightly
off at the grasp fails the whole 500-step episode.

## 5. The fair test's first version crashed, for an unrelated reason

The fair test (`code/fair_test_latent_guided_actor.ipynb`) asks the question in
GFP's own terms: does a latent π_ω give a better **actor**? Both arms continue
the same pretrained agent for 2·10⁵ steps.
- **Arm A (the authors' VaBC) reached 47.6 %** (evaluations of 46.2, 44.1 and 52.5).
- **Arm B diverged to NaN within 2·10⁴ steps.** Version 1 also fed the frozen
  latent policy's actions into the critic's Bellman target (`target_agg =
  mean`). The critic had never trained on such actions and over-valued them,
  and the error compounded: the classic offline-RL failure.
- **Version 2** changes only the actor's guidance and stops any arm that
  diverges. It has not been run yet (`results/data/tables/fair_test_v1_seed0.json`).

## What would be needed to test the idea properly

1. **A task where averaging is the actual failure.** First measure, at bimodal
   states, the share of VaBC's samples that fall *between* the groups (the
   `mode_coverage` metric in `src/latent_gfp/bimodal.py`). Only then expect a
   latent space to help.
2. **Labels with signal.** For example, use only the clearly good and clearly
   bad actions (top and bottom quantiles of λΔQ), or Monte-Carlo returns,
   instead of the sign of a Q difference of about 0.5 %.
3. **Conditioning instead of separating.** Feed the label into the flow and
   sample with "good" (classifier-free guidance), rather than relying on the
   latent geometry to carry it.
4. **Several seeds.** At 100 episodes per evaluation, differences of a few
   points are invisible with one seed.
