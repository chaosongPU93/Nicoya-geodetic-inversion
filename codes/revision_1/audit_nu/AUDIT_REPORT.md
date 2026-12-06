# Audit of the Poisson's-ratio (R2.2) work, 2026-11-01

Scope: plan, implementation, computation, analysis, text. Result: **the conclusion stands** (no error found that changes it); two wording fixes
and two optional gaps are listed at the end. Checks marked [new] were done in this audit; the others were done earlier and are re-listed.

## 1. Plan and assumptions
- Reviewer question (R2.2): effect of relaxing constant nu = 1/4. Covered by (i) constant nu_bar = nu(1.78) = 0.2694 (H and amplified 3D mu), (ii) laterally
  varying nu from the tomographic Vp/Vs, amplified x2.5 (power law on r relative to 1D), clipped [0.05, 0.45]; interseismic locking only, gamma = 3e3.
- nu(r) = (r^2 - 2)/(2(r^2 - 1)) is the correct inverse of r^2 = 2(1-nu)/(1-2nu) [new: 0.25 <-> r = sqrt(3)]. The compliance used, 1/(2mu)[s - nu/(1+nu) tr(s) I],
  equals the textbook form since lambda/(3 lambda + 2 mu) = nu/(1+nu) [new].
- 1D Vp/Vs is exactly 1.78 at all depths (asserted in the script), so nu_bar is unambiguous. The tomography columns are self-consistent: |vp/vs - vp_vs_ratio| <= 0.0086 [new].
- Limitations (real, not errors): the tests span only the tomographic nu range (0.19-0.31, amplified 0.05-0.35); the data cannot discriminate nu (nu changes the
  predicted data by 0.02-0.07 mm/yr rms, max 0.18, vs data std 0.5-1.8 mm/yr; misfit changes 0.3-0.6%) [new]; large local nu contrasts (e.g. 0.4+ in a fault zone or serpentinized
  wedge) are not tested (a uniform nu = 0.30 changes the forward stations by ~7% in N and U, so bigger departures would matter more); single gamma; interseismic only.

## 2. Implementation
- [new] nu enters only through AEsigma, used only in PDEVarf and PDEVarf_TanhSlip, both given nu_fun; no other use of nu in the run script (grep). Moment/potency do not involve nu.
- [new] Script diff vs the original 3D script = nu plumbing + run-mode logic only. Form-compiler quadrature degree is 5 in the new script and in all three old scripts (H, 1D, 3D).
- [new] Builder re-read: same "interpolate then amplify" order as mu; same Delaunay hull and step-lookup side as mu; linear interpolation cannot overshoot nodal values;
  the (0, 0.5) check runs after clipping; clip counts are reported. Anomaly mode reproduces the saved nu/Vp-Vs fields of the earlier runs bit for bit (0.0).
- H path: the else-branch of the new script (interpolate -> vector2Function -> mu_expression, CG1) has the same structure as the original H script [new, code read, not yet validated numerically, see gaps].

## 3. Computation
- mu of amp_nubar and amp_nuPL is bit-identical to the paper's amplified mu (all 234,885 DOFs, difference 0.0); H run log shows mu = 40 GPa, nu = 0.269415; same data file, gamma, rho, mesh.
- nu_true of the PL run = check-script field (0.0); 9 DOFs (0.004%) clipped, all at 0.05; outside the hull nu = nu_bar to 4e-16.
- CG: rel_tolerance 1e-9, converged in 39 / 42 / 40 iterations (earlier runs 41); final (Br, r) ~1e-13 from 1.8e6, i.e. ~3e-10 relative [new]: solver noise is negligible next to the 0.5% effects.
- All outputs finite; no warning/error text in the three logs [new].
- Forward operator vs old inversions: ori_nu025 and amp_nu025 forwards reproduce the old d_cal to 0.0005 mm/yr (the file's 6-decimal precision) [amp_nu025 is new].
- Self-consistency: forward of each new run's own slip with its own mu and nu reproduces its d_cal to 0.0005 mm/yr (H, 3D nubar, 3D PL); controls with the wrong nu differ by 0.15-0.18 mm/yr (300x larger).

## 4. Analysis and text
- [new] Independent recomputation of every number in the draft's backing table from the raw m_s_fault / moment / L-curve files agrees with r22_nu_metrics.csv.
- Existing Table 1 / S1 rows reproduce exactly with the MS's rounding convention (values rounded to 0.01 before the percentages); the new rows use the same convention.
- [new] Claim "at most 1% of the homogeneous peak": relative to nu = 1/4 the maxima are 0.60% (H, nubar), 0.76% (3D, nubar), 0.71% (3D, PL); the lateral part alone relative to nubar is 1.04%
  (0.00996), so the response now says "about 0.01 (about 1%)". The mu effect on the same measure is 12-14% (range width 16-19%).
- [new] Local relative changes where locking > 0.2: median 0.4-0.8%, 95th percentile <= 2.0%, max 3.4% (largest lateral-nu change at the deep edge, 40 km depth, locking 0.12).
- [new] Physical consistency: the forward sensitivity is linear in dnu to 1.4% (0.269 vs 0.30), and the relative changes in N and U (2.8%, 2.5%) match d ln(alpha) = 2.66% for alpha = 1/(2(1-nu)) between 0.25 and 0.2694; the potency
  decrease (-0.9 to -1.5%) has the sign and size expected when the predicted displacements rise ~1-3% and the data are refit.
- [new] Cross-validation of two different lateral-nu formulations: the old linear-anomaly run (c = 2.5 on a 0.25 base) and the new power-law run give lateral-effect maps correlated at 0.998
  (dMax -0.61% vs -0.70%, potency +0.21% vs +0.25%, rms ratio 1.16, as expected for the longer tails of the power law).

## 5. Fixed in this audit
1. Response wording "at most 0.01 (1%)" -> "about 0.01 (about 1%)" (revision_drafts_groupB.md).
2. Stale note in memory (new rows use unrounded) corrected.

## 6. Gaps from the first audit: closed (2026-11-01, afternoon)
1. H forward test at nu = 0.25 with the OLD H slip (`mul40u40`) vs the OLD `d_cal_..._mul40u40.txt` (cols 3:6): rms difference 0.0003 / 0.0003 / 0.0003 mm/yr (E/N/U); the nu-bar vs 0.25 control differs by 0.016 / 0.024 / 0.039 mm/yr. PASSED: the homogeneous chain is validated like the original- and amplified-mu chains (`audit_forward.py H_nu025_old`, log `logs/audit_fwd_H_nu025_old.log`).
2. A same-script control inversion (H with nu = 0.25) is not needed after gap 1 passed.

## 7. Follow-up after Thorsten's reply (run 4: homogeneous mu + amplified variable nu)
- New mode `H_nuPL` in the run script. Forward predictions (fixed H(nu-bar) slip, `audit_forward.py H_nuPL`, `H_nuPL_c5`): lateral nu x2.5 changes the stations by 0.067 / 0.063 / 0.106 mm/yr rms (E/N/U), x5 by 0.14 / 0.13 / 0.23 (response 2.07-2.13 times, pattern corr >= 0.998: linear). The same-slip H(nu-bar) baseline reproduces its own d_cal to 0.0003 mm/yr.
- Bug found and fixed before the inversion produced results: in the first launch `H_nuPL` (contrast_factor = 1.0) fell into the `contrast_factor == 1.0` tag branch, giving file tag `_DeShon3D_ref_1_hull_nuVpVsPL` instead of `_mul40u40_nuVpVsPL` (computation was the homogeneous mu, only the names were wrong). Fixed (`run_mode in ("H_nubar", "H_nuPL")`), job restarted at ~17:34, 8 stale wrong-tag files from the first launch deleted.
- Run 4 itself (theo1, 17:34 to 20:15 on 2026-11-01): PASSED. CG converged in 40 iterations (final norm 8.93e-7), no NaN/errors, "All Het Inversion Finished!"; nu field identical to run 3's (9 DOFs clipped). Self-consistency forward `H_nuPL_self` (theo4, 26 min) vs run 4's d_cal (cols 3:6): rms 0.00029 / 0.00029 / 0.00029 mm/yr (E/N/U), max 0.0005 (6-decimal precision of the file); the wrong-nu control is ~0.15 mm/yr.
- Run 4 metrics (`r22_nu_metrics.py`): peak 0.9543, potency 9.148e8, misfit 0.0286; lateral nu in H vs H(nu-bar): dLock [-0.0077, +0.0096], rms 0.0021, dMax -0.57%, potency +0.17%. Forward prediction (fixed H(nu-bar) slip) was ~1-2% of the peak; the inversion gives 1.8% range: consistent. Pattern tests: lateral-nu effect in H vs in 3D corr 0.964; vs the mu effect corr 0.657, rms ratio 0.068, range ratio 0.095, best-fit scale 9.6 (43% of the mu-effect variance).
- Station-volume comparison of nu and mu anomalies (`codes/revision/r22_nu_vs_mu_size.py`): see its log; maps `r22_nu_maps.py`. One tomography node has amplified mu <= 0 (the mesh interpolation minimum is 4.0 GPa, so the inversions are unaffected).
