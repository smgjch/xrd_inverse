# cVAE + Physics: P0–P2 exploration, 2026-12-04

> Historical P0–P2 snapshot used by the stage paper. Later P1 controls, P3 and OOD audits are in [PILOT_FINDINGS.md](PILOT_FINDINGS.md). Statements below about pending publication or future experiments describe that earlier snapshot; main and multi-seed work were subsequently cancelled.


Status: P0–P2 implementation and all pilot experiments completed; P3 deliberately excluded.
24 matched continuation fits, 80 P2 distributions, and four standard P1 exports
were evaluated; this remains a single-seed development pilot.

The Dec 2 fair-startline model supersedes the historical small cVAE: v2 C90 is
91.39–93.31%, not 70–83%. The testable objective is improved ES and deployable
point accuracy at maintained calibration, relative to this shared-encoder model
and the same-view physics128 reference. No improvement is presumed.

## P0

`TorchXRD` directly evaluates the same atomic scattering factors, shell sums,
Lorentz-polarization factor, peak normalization and Gaussian spectrum as the
authoritative simulator. Offline constants contain fixed fractional-coordinate
structure coefficients, not frozen intensities. Runtime uses pure torch.
The simulator has reflection-range/weak-intensity cutoffs, coincident-peak
merging and a max normalizer: derivatives are piecewise, not globally smooth.
Float64 accuracy and seven-parameter finite-difference gradients are tested
against independent pymatgen/NumPy spectra. Float32/NPU has finite precision.

Blind models generate 7 prior-CDF coordinates (a,c,width,shift,log-scale,bg,slope).
The joint conditional decoder has correlated theta and diagonal nuisance given
shared latent z; marginal dependence is carried through z. Discarding nuisance
samples marginalizes this *learned joint approximation*, not necessarily the
true posterior. Training nuisance values are deterministically reconstructed
only for existing train IDs. There are no new noisy simulations. Validation and
test never reconstruct or access hidden nuisance. This extra supervision is
shared by every new joint ablation and disclosed separately from legacy models.

## P1 preregistered pilot

Continue from each frozen 100-epoch fair cVAE checkpoint on the 5,000 existing
v2 train spectra (one per structure) of the union release. Use its complete
3,072-spectrum v2 validation set and 256 fixed samples; validation ES selects
checkpoint. Thirty epochs, AdamW lr 5e-5, batch 128, seed 0, cosine lr to 10%,
grad norm cap 5. Same starting weights and shuffle seed in each ablation.
All results are a matched continuation pilot, not fresh 100-epoch training.

| Variant | Residual feedback | Physical weight | Objective |
|---|---:|---:|---|
| base | no | 0 | supervised joint/2D cVAE |
| feedback | yes | 0 | supervised joint/2D cVAE |
| vi | no | 0.01 | supervised + finite-mixture reverse KL |
| feedback_vi | yes | 0.01 | supervised + finite-mixture reverse KL |
| naive | yes | 0.01 | supervised + expected NLL (negative control) |
| feedback_vi_01 | yes | 0.1 | larger-weight sensitivity |

Feedback uses a frozen common initial cVAE to estimate theta. Blind uses the
public nuisance prior center for this initial spectrum. Two extra channels
are masked normalized log expected counts and masked log residual. A zero
initialized extra stem makes the initial encoder identical to the baseline.
The context supplies information to a probabilistic decoder; no residual
minimization is imposed in the feedback-only variant.

For VI, draw L=16 prior latent values and form the equally weighted mixture
q_L(u|y)=sum_l p(u|z_l,y)/L. Draw one reparameterized output per component.
Compute the exact log density of this finite mixture with logsumexp and the
logistic Jacobian. Minimize E[NLL(y|u)+log q_L(u|y)], where u has uniform prior
in its 2D/7D box. This is an entropy-aware random-mixture reverse-KL objective;
E KL(q_L||p) upper-bounds KL(q||p), and is not an exact continuous-marginal ELBO.
Avoid k-NN density estimation in 7D at K=16 and do not call kernel repulsion an
exact entropy. NLL is summed on observed bins; NLL and log q have the same
weight. No likelihood normalization independently changes the temperature.
Use 16 random observations/batch for physics, and ramp the whole VI coefficient
over five epochs. Record physics evaluations, wall time and selected epoch.

P1 test predictions are raw cVAE draws and can use the existing posterior
protocol. For observations outside v2, the initial frozen cVAE is retained
using only the public measurement design; P3/no-signal prior fallback is absent.

## P2

SVGD operates in logit coordinates with the uniform-box Jacobian and fixed
initial affine preconditioning; blind targets the complete joint posterior.
Five/ten steps and 256 particles are approximate finite-budget inference.
Kernel repulsion does not guarantee calibration, mode discovery or convergence.
Use the same implementation and forward budget for MDN, NSF and cVAE. For old
theta-only blind proposals nuisance begins at independent public prior draws;
the joint cVAE uses its generated nuisance. Disclose this initialization gap.

Refined particles are dependent and do not qualify as original iid posterior
samples in the frozen protocol. Save experimental outputs separately, with
empirical-distribution ES, coverage/width, point metrics, costs and limitations.
Naive GD/Top-K are diagnostic controls; candidate pools remain candidate pools.
The SNIS utility requires an actual evaluable proposal density; it does not
pretend a noisy cVAE marginal density is exact. Resampling is iid conditional
on the finite pool, not iid from the exact physical posterior.

All inference choices use validation only. Pilot test is already a development
set; any publication claim requires future frozen confirmation and seeds.
Compare only matched views, retain failed/negative results and the three
uncertified observations from the numerical reference audit.

## Reproduction and artifacts

The training and evaluation jobs use immutable source archives with SHA-256
checks before extraction. Training is code-v1; complete NPU evaluation is
code-v5. The later analysis/report scripts do not change either experiment.

- `examples.evaluate_physics_exploration`: per-stage evaluation and CPU validation.
- `examples.run_physics_evaluation`: CPU/NPU trajectory gate, frozen P2 plan,
  four-config evaluation, selected P1 exports through the existing protocol.
- `examples.compare_physics_reference`: matched empirical energy distances,
  principal-direction width ratios, certified-reference sensitivity, and
  illustrations selected only by reference elongation.
- `examples.summarize_physics_exploration`: full matrix and paired cluster CIs,
  including SVGD versus GD and Top-K.
- `examples.finalize_physics_report`: requires all 24 P1 / 80 P2 / 4 reference
  rows and four successful official P1 scores, then renders Markdown and TeX.

Do not compare an empirical particle ES to the official independent-pair ES.
The former includes finite empirical-measure bias; the latter is unbiased for
population ES only under iid draws. Both are stored for raw learned samples.
A forward-call budget match does not match backward/kernel cost or wall time.

Illustrations use exposure-300 mixed-window cases at the median and 90th
percentile of reference covariance elongation, among certified references.
This illustrative selection does not use method performance or hidden truth.
The original calibrated archive stores a complete aggregate convergence audit;
the blind archive additionally stores observation-level certification.

The joint head versus the old theta-only head is not isolated from extra
nuisance supervision and the continuation budget in this pilot. The matched
new base isolates feedback/VI within the same 7D family. Establishing a causal
advantage of joint decoding itself requires another matched theta-only
continuation, and is not claimed here.

The posterior geometry figures show corrections toward physical ridges,
not convergence certificates. Top-K can have smaller empirical ES or energy
distance while losing interval coverage; all these tradeoffs are retained.
The v2 subset includes one uncertified numerical reference in each blind
configuration. Excluding those observations preserves a negative paired
SVGD10-minus-raw cVAE energy-distance interval in all four configurations.
`examples.certified_reference_sensitivity` reproduces this exclusion check
from the cached per-observation reference-distance files.

Source and execution records:

- Training archive `code-v1.tar.gz`: `f8d41a802167882cca04649517af4f4fa8d5ec89681fd0ffc185a804eaac12c5`.
- NPU evaluation archive `code-v5.tar.gz`: `ea01416821cb3de60ca35d471c528ee3435b8cc48b4937928f5a94af9339fab0`.
- Training and evaluation completed on Ascend910B2. An attempted A100 run failed before training because its storage mount was unavailable; CUDA execution is not validated.
- CPU/NPU SVGD trajectory gate: maximum normalized-coordinate difference
  `5.4241e-6` across both prototypes and 2D/7D five-step checks.

The unchanged benchmark scorer accepted all four selected P1 exports. P2
remains an experimental empirical-distribution analysis, not a posterior
submission. `research_report.md`, `matrix.csv`, `paired_comparisons.json`, and
`reference_comparison/` in the NAS experiment root contain the completed
results and limitations. The v2 benchmark has not been published by this work.
