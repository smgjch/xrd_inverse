# Pilot cVAE + Physics follow-up

Scope: single-seed synthetic Pilot only. Main data, main numerical references, three-seed training and scaling curves were cancelled by the user. No main job was submitted.

P1 L64 strict paired validation wins: 2/4. Stop exploration: True. Further corrected fits allowed: 0. Selected representative: L16.
Include the 7D no-physics family under the validation selection rule: False. This selection does not establish a causal gain.

## Locked validation settings

|Config|Kernel|Schedule|C90 (%)|Target feasible|
|---|---|---|---:|---|
|rutile/calibrated|joint|constant|92.643|None|
|rutile/blind|joint|constant|88.932|False|
|zno/calibrated|joint|constant|91.927|None|
|zno/blind|joint|inverse_sqrt_10|87.891|False|

## Raw iid board — full Pilot v2, 512 structures

|Config|Method|ES [structure-bootstrap 95% CI]|C90 (%)|MRE (%)|
|---|---|---:|---:|---:|
|R-C|cvae|0.038244 [0.035955, 0.040605]|93.311|0.3537|
|R-C|mdn|0.043634 [0.040843, 0.046510]|93.343|0.4027|
|R-C|nsf|0.040170 [0.037919, 0.042596]|93.978|0.3770|
|R-C|p1|0.037351 [0.035008, 0.039690]|91.455|0.3507|
|R-B|2d_base|0.041606 [0.039428, 0.043723]|92.122|0.3845|
|R-B|cvae|0.042247 [0.040061, 0.044429]|92.171|0.3889|
|R-B|joint_base|0.041795 [0.039629, 0.043896]|92.643|0.3846|
|R-B|mdn|0.045558 [0.043115, 0.048047]|92.611|0.4166|
|R-B|nsf|0.040428 [0.038287, 0.042689]|91.504|0.3769|
|R-B|p1|0.041754 [0.039527, 0.043840]|89.111|0.3892|
|Z-C|cvae|0.090101 [0.085789, 0.094433]|92.660|0.9277|
|Z-C|mdn|0.090816 [0.085992, 0.095571]|91.813|0.9468|
|Z-C|nsf|0.088229 [0.083586, 0.092931]|92.041|0.9152|
|Z-C|p1|0.088147 [0.083709, 0.092495]|90.609|0.9119|
|Z-B|2d_base|0.090578 [0.086228, 0.094799]|90.771|0.9302|
|Z-B|cvae|0.091009 [0.086718, 0.095205]|91.390|0.9347|
|Z-B|joint_base|0.090559 [0.086336, 0.094676]|91.585|0.9322|
|Z-B|mdn|0.090698 [0.086235, 0.095031]|91.585|0.9445|
|Z-B|nsf|0.089835 [0.085411, 0.094308]|90.169|0.9301|
|Z-B|p1|0.089610 [0.085387, 0.093769]|88.818|0.9252|

## Particle board — physics128 v2, 2,560 likelihood forwards

|Config|Method|Mode|V-ES|C90 (%)|MRE (%)|
|---|---|---|---:|---:|---:|
|R-C|cvae|gd10|0.037790|90.820|0.3473|
|R-C|cvae|raw|0.040954|93.490|0.3736|
|R-C|cvae|svgd10|0.037198|93.359|0.3430|
|R-C|cvae|topk|0.033226|74.674|0.2966|
|R-C|mdn|gd10|0.041862|90.169|0.3816|
|R-C|mdn|raw|0.046179|93.490|0.4185|
|R-C|mdn|svgd10|0.041265|93.490|0.3753|
|R-C|mdn|topk|0.032914|77.734|0.2928|
|R-C|nsf|gd10|0.038524|91.276|0.3521|
|R-C|nsf|raw|0.041768|94.141|0.3830|
|R-C|nsf|svgd10|0.038078|94.531|0.3487|
|R-C|nsf|topk|0.030911|77.669|0.2758|
|R-C|p1|gd10|0.037381|87.826|0.3455|
|R-C|p1|raw|0.040064|91.732|0.3687|
|R-C|p1|svgd10|0.036868|91.471|0.3430|
|R-C|p1|topk|0.033707|69.987|0.2997|
|R-B|2d_base|gd10|0.042373|85.482|0.3882|
|R-B|2d_base|raw|0.044179|91.536|0.4044|
|R-B|2d_base|svgd10|0.042116|88.737|0.3889|
|R-B|2d_base|topk|0.041223|86.393|0.3883|
|R-B|cvae|gd10|0.043231|85.677|0.3945|
|R-B|cvae|raw|0.045135|91.992|0.4115|
|R-B|cvae|svgd10|0.042896|88.672|0.3940|
|R-B|cvae|topk|0.041883|87.240|0.3908|
|R-B|joint_base|gd10|0.042641|86.979|0.3891|
|R-B|joint_base|raw|0.044430|92.318|0.4051|
|R-B|joint_base|svgd10|0.042382|89.714|0.3899|
|R-B|joint_base|topk|0.041542|87.500|0.3900|
|R-B|mdn|gd10|0.045583|87.174|0.4146|
|R-B|mdn|raw|0.047583|92.513|0.4278|
|R-B|mdn|svgd10|0.045230|90.495|0.4107|
|R-B|mdn|topk|0.042776|87.174|0.3903|
|R-B|nsf|gd10|0.041629|85.547|0.3834|
|R-B|nsf|raw|0.042681|90.755|0.3916|
|R-B|nsf|svgd10|0.041314|89.193|0.3815|
|R-B|nsf|topk|0.040332|86.198|0.3713|
|R-B|p1|gd10|0.042585|83.008|0.3904|
|R-B|p1|raw|0.044185|88.802|0.4071|
|R-B|p1|svgd10|0.042234|86.263|0.3901|
|R-B|p1|topk|0.040900|83.789|0.3800|
|Z-C|cvae|gd10|0.083644|90.625|0.8678|
|Z-C|cvae|raw|0.088697|93.815|0.9047|
|Z-C|cvae|svgd10|0.083379|93.945|0.8655|
|Z-C|cvae|topk|0.081007|82.292|0.8549|
|Z-C|mdn|gd10|0.085455|88.151|0.8820|
|Z-C|mdn|raw|0.089553|92.057|0.9171|
|Z-C|mdn|svgd10|0.085248|91.797|0.8798|
|Z-C|mdn|topk|0.090855|74.935|0.8686|
|Z-C|nsf|gd10|0.083025|89.323|0.8570|
|Z-C|nsf|raw|0.086592|93.034|0.8923|
|Z-C|nsf|svgd10|0.082863|93.164|0.8559|
|Z-C|nsf|topk|0.092886|72.721|0.8599|
|Z-C|p1|gd10|0.083358|86.393|0.8661|
|Z-C|p1|raw|0.086929|91.406|0.8938|
|Z-C|p1|svgd10|0.083118|90.169|0.8653|
|Z-C|p1|topk|0.080280|77.799|0.8439|
|Z-B|2d_base|gd10|0.086863|88.216|0.8971|
|Z-B|2d_base|raw|0.089704|91.992|0.9148|
|Z-B|2d_base|svgd10|0.086834|90.169|0.8958|
|Z-B|2d_base|topk|0.087306|86.133|0.9215|
|Z-B|cvae|gd10|0.086988|89.388|0.8973|
|Z-B|cvae|raw|0.090254|91.797|0.9200|
|Z-B|cvae|svgd10|0.086943|91.341|0.8967|
|Z-B|cvae|topk|0.087088|87.240|0.9176|
|Z-B|joint_base|gd10|0.086882|89.062|0.8905|
|Z-B|joint_base|raw|0.089811|92.057|0.9121|
|Z-B|joint_base|svgd10|0.086874|91.211|0.8915|
|Z-B|joint_base|topk|0.086177|87.891|0.8938|
|Z-B|mdn|gd10|0.088371|89.453|0.9223|
|Z-B|mdn|raw|0.090176|92.708|0.9359|
|Z-B|mdn|svgd10|0.088385|92.773|0.9215|
|Z-B|mdn|topk|0.085294|89.714|0.8823|
|Z-B|nsf|gd10|0.087239|87.370|0.9085|
|Z-B|nsf|raw|0.088413|90.820|0.9186|
|Z-B|nsf|svgd10|0.087073|90.104|0.9079|
|Z-B|nsf|topk|0.085645|87.370|0.8940|
|Z-B|p1|gd10|0.087330|84.310|0.8945|
|Z-B|p1|raw|0.089428|88.932|0.9119|
|Z-B|p1|svgd10|0.087306|86.523|0.8956|
|Z-B|p1|topk|0.086674|82.943|0.8998|

## Point versus generative physics control — physics128 v2

|Config|ConvNeXt raw MRE (%)|ConvNeXt GD10 MRE (%)|Paired change [95% CI]|
|---|---:|---:|---|
|rutile/calibrated|0.3327|0.3211|-0.0117 [-0.0132, -0.0102]|
|rutile/blind|0.3890|0.3840|-0.0051 [-0.0059, -0.0043]|
|zno/calibrated|0.8676|0.8570|-0.0106 [-0.0118, -0.0095]|
|zno/blind|0.8976|0.8952|-0.0024 [-0.0034, -0.0015]|

## Interpretation limits

- Confidence intervals resample structure clusters, conditional on one trained seed. No seed standard deviation is reported.
- Pilot results had already been inspected. The 16 Holm-adjusted SVGD/raw comparisons are exploratory, not independent confirmation.
- Empty masks imply the prior exactly. Observed zero counts retain Poisson information; their prior fallback is a declared heuristic.
- SVGD, GD, Top-K and SMC reference particles are not relabelled as iid neural posterior samples. Their rank histograms are descriptive.
- Calibrated broadening exposes the true width; Blind broadening may violate nuisance support. Voigt and unmasked missing peaks test different forms of nominal-model mismatch.
- Numerical convergence certification does not certify model adequacy. Geometry results include all references and a certified-only sensitivity analysis.
- The R-C reference archive retained its all-certified export and aggregate convergence audit, but not its row-level diagnostics. Certification uses both retained records and reports this provenance explicitly.
- Point refinement exports one median point. Its perturbed cloud is not a posterior, and no universal impossibility claim is made about point-based initialization.
- GD10 uses the same transformed logit target, uniform-prior Jacobian and step schedule, but applies individual particle gradients without either kernel averaging or repulsion. It is not a converged MAP solution or an isolation of the repulsive term alone.
- Continuation adapters route observations outside the exact public v2 mask/exposure designs to the frozen initial cVAE. Their non-v2 OOD rows therefore audit the deployed routing plus P2, not generalization of the continued P1/7D head itself; repeated identical rows are not independent evidence.
- The missing historical supplemental_scan CSV is outside the official current analysis scope.
- Latency measures the loaded model/operator path through returned samples, including physical input preparation and transfers; model loading, file I/O and scoring are excluded. Per-condition timings avoid pooling narrow-window and full-spectrum cost.
- Full-view raw and particle-view raw use NPU batches of 32 and 2. They are not assumed bitwise identical: tiny numeric changes can occasionally switch an MDN categorical draw. Each particle comparison uses its own matched raw particles; the archive records common-view ES/coverage differences and verifies the ES displacement bound without altering either prediction file.
- Hardware, immutable archives, input hashes and the exact validation selections are retained alongside results. v2 publication was not performed.

Two audit workers resumed after an overly strict support check rejected one finite NSF coordinate each (maximum excess 3.6e-7 of prior width). The scorer now matches the frozen adapter tolerance of 1e-6; original predictions are retained byte-for-byte, without clipping or model/hyperparameter changes. See pilot_scoring_compatibility.json.
