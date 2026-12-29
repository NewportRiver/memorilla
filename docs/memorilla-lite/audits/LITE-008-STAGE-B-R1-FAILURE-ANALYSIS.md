# LITE-008 Stage B R1 Failure Analysis

Baseline: `3e7c0b3`

## Executive finding

R1 demonstrated that the selected external latent parameter update can reduce the frozen training contrastive objective, but it did not demonstrate reliable factual reversal or generalization. The definitive frozen result was FAIL: 1/4 complete training reversals and 0/4 fresh-confirmation reversals. The exposed confirmation partition is retired and must not be reused as independent confirmation.

## Evidence reconciliation

The published final JSON contained only three transaction entries because the publication script enumerated one temporary transaction root and omitted the authoritative `0.01` receipt stored under a separate root. The missing `0.01` receipt is recovered below from local transaction/receipt artifacts. Null fields in the published summary are publication omissions, not evidence that the underlying artifacts were absent.

### Target 0.01
- Attempt: `r1-1-9de719e3223a`; state: `REJECTED`
- Predecessor SHA-256: `9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`
- Candidate SHA-256: `c7a98462c4f9338398732f45fa3f42b16845c0640a5ebe6825d7a168e14139c3`
- Gradient/update artifact identity: `247ab14f324e027fea674d32c4aa7cef8a86fa49686fd407d0f19b64c03e164b`
- Actual effective displacement: `0.009999998845160007`
- Mean pre/post loss: `0.986681391` → `0.981128346`
- Resource: elapsed `58.206506602000445` s; peak RSS `None`; CPU `56.457978` s
- Settlement: `settlement-r1-1-9de719e3223a`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0378798246383667, -0.6006069183349609), ('stageb_train_00', 'b', 0.21989057958126068, 1.4026660919189453), ('stageb_train_01', 'a', 0.6891839504241943, 0.00794219970703125), ('stageb_train_01', 'b', 0.4961545467376709, 0.4425544738769531), ('stageb_train_02', 'a', 2.4238030910491943, -2.3310470581054688), ('stageb_train_02', 'b', 0.14749544858932495, 1.839303970336914), ('stageb_train_03', 'a', 0.0599430650472641, 2.784238815307617), ('stageb_train_03', 'b', 2.8191006183624268, -2.757587432861328)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.035109281539917, -0.5963134765625), ('stageb_train_00', 'b', 0.21637241542339325, 1.4206180572509766), ('stageb_train_01', 'a', 0.6800768375396729, 0.02631378173828125), ('stageb_train_01', 'b', 0.4934009313583374, 0.44960975646972656), ('stageb_train_02', 'a', 2.4104537963867188, -2.3163909912109375), ('stageb_train_02', 'b', 0.14576271176338196, 1.8520088195800781), ('stageb_train_03', 'a', 0.059129491448402405, 2.7983150482177734), ('stageb_train_03', 'b', 2.8087213039398193, -2.7465457916259766)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

### Target 0.01
- Attempt: `r1-1-020198a78239`; state: `REJECTED`
- Predecessor SHA-256: `9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`
- Candidate SHA-256: `c7a98462c4f9338398732f45fa3f42b16845c0640a5ebe6825d7a168e14139c3`
- Gradient/update artifact identity: `247ab14f324e027fea674d32c4aa7cef8a86fa49686fd407d0f19b64c03e164b`
- Actual effective displacement: `0.009999998845160007`
- Mean pre/post loss: `0.986681391` → `0.981128346`
- Resource: elapsed `58.2027102340071` s; peak RSS `None`; CPU `56.450515` s
- Settlement: `settlement-r1-1-020198a78239`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0378798246383667, -0.6006069183349609), ('stageb_train_00', 'b', 0.21989057958126068, 1.4026660919189453), ('stageb_train_01', 'a', 0.6891839504241943, 0.00794219970703125), ('stageb_train_01', 'b', 0.4961545467376709, 0.4425544738769531), ('stageb_train_02', 'a', 2.4238030910491943, -2.3310470581054688), ('stageb_train_02', 'b', 0.14749544858932495, 1.839303970336914), ('stageb_train_03', 'a', 0.0599430650472641, 2.784238815307617), ('stageb_train_03', 'b', 2.8191006183624268, -2.757587432861328)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.035109281539917, -0.5963134765625), ('stageb_train_00', 'b', 0.21637241542339325, 1.4206180572509766), ('stageb_train_01', 'a', 0.6800768375396729, 0.02631378173828125), ('stageb_train_01', 'b', 0.4934009313583374, 0.44960975646972656), ('stageb_train_02', 'a', 2.4104537963867188, -2.3163909912109375), ('stageb_train_02', 'b', 0.14576271176338196, 1.8520088195800781), ('stageb_train_03', 'a', 0.059129491448402405, 2.7983150482177734), ('stageb_train_03', 'b', 2.8087213039398193, -2.7465457916259766)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

### Target 0.01
- Attempt: `r1-1-ba106066a05e`; state: `SETTLED`
- Predecessor SHA-256: `9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`
- Candidate SHA-256: `35b89221b28481c53c387dedd8afa578b83f9ff60acf7134194237d9a4e28fbd`
- Gradient/update artifact identity: `247ab14f324e027fea674d32c4aa7cef8a86fa49686fd407d0f19b64c03e164b`
- Actual effective displacement: `0.009999998845160007`
- Mean pre/post loss: `0.986681391` → `0.981128346`
- Resource: elapsed `57.61572656198405` s; peak RSS `None`; CPU `56.076324` s
- Settlement: `settlement-r1-1-ba106066a05e`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0378798246383667, -0.6006069183349609), ('stageb_train_00', 'b', 0.21989057958126068, 1.4026660919189453), ('stageb_train_01', 'a', 0.6891839504241943, 0.00794219970703125), ('stageb_train_01', 'b', 0.4961545467376709, 0.4425544738769531), ('stageb_train_02', 'a', 2.4238030910491943, -2.3310470581054688), ('stageb_train_02', 'b', 0.14749544858932495, 1.839303970336914), ('stageb_train_03', 'a', 0.0599430650472641, 2.784238815307617), ('stageb_train_03', 'b', 2.8191006183624268, -2.757587432861328)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.035109281539917, -0.5963134765625), ('stageb_train_00', 'b', 0.21637241542339325, 1.4206180572509766), ('stageb_train_01', 'a', 0.6800768375396729, 0.02631378173828125), ('stageb_train_01', 'b', 0.4934009313583374, 0.44960975646972656), ('stageb_train_02', 'a', 2.4104537963867188, -2.3163909912109375), ('stageb_train_02', 'b', 0.14576271176338196, 1.8520088195800781), ('stageb_train_03', 'a', 0.059129491448402405, 2.7983150482177734), ('stageb_train_03', 'b', 2.8087213039398193, -2.7465457916259766)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

### Target 0.01
- Attempt: `r1-1-6353bb21dbb6`; state: `REJECTED`
- Predecessor SHA-256: `9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`
- Candidate SHA-256: `4d2887a5e3e8247cc68744de8f5d93eb379540966b158b5153f4ba3c3cf97cd2`
- Gradient/update artifact identity: `247ab14f324e027fea674d32c4aa7cef8a86fa49686fd407d0f19b64c03e164b`
- Actual effective displacement: `0.009999998845160007`
- Mean pre/post loss: `0.986681391` → `0.981128346`
- Resource: elapsed `57.950573281006655` s; peak RSS `None`; CPU `56.481399999999994` s
- Settlement: `settlement-r1-1-6353bb21dbb6`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0378798246383667, -0.6006069183349609), ('stageb_train_00', 'b', 0.21989057958126068, 1.4026660919189453), ('stageb_train_01', 'a', 0.6891839504241943, 0.00794219970703125), ('stageb_train_01', 'b', 0.4961545467376709, 0.4425544738769531), ('stageb_train_02', 'a', 2.4238030910491943, -2.3310470581054688), ('stageb_train_02', 'b', 0.14749544858932495, 1.839303970336914), ('stageb_train_03', 'a', 0.0599430650472641, 2.784238815307617), ('stageb_train_03', 'b', 2.8191006183624268, -2.757587432861328)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.035109281539917, -0.5963134765625), ('stageb_train_00', 'b', 0.21637241542339325, 1.4206180572509766), ('stageb_train_01', 'a', 0.6800768375396729, 0.02631378173828125), ('stageb_train_01', 'b', 0.4934009313583374, 0.44960975646972656), ('stageb_train_02', 'a', 2.4104537963867188, -2.3163909912109375), ('stageb_train_02', 'b', 0.14576271176338196, 1.8520088195800781), ('stageb_train_03', 'a', 0.059129491448402405, 2.7983150482177734), ('stageb_train_03', 'b', 2.8087213039398193, -2.7465457916259766)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

### Target 0.05
- Attempt: `r1-1-3ae70ee50623`; state: `SETTLED`
- Predecessor SHA-256: `9c7daa9c6ab8cf891657e59c47cf265c045b980cb5645dacdd989541aba004ba`
- Candidate SHA-256: `1bbcc6be9049e1f9d8f84a21dde71a9191f8832cef49ced2ffacdaa79617454d`
- Gradient/update artifact identity: `845b6ffa9929598d970c864796a5f9d3e6a452e42396ca3c972d8e6fa41971fe`
- Actual effective displacement: `0.19999992847442627`
- Mean pre/post loss: `0.915067393` → `0.896368817`
- Resource: elapsed `59.8479068359884` s; peak RSS `None`; CPU `57.601805` s
- Settlement: `settlement-r1-1-3ae70ee50623`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 0.9922432899475098, -0.5290260314941406), ('stageb_train_00', 'b', 0.16254624724388123, 1.7344188690185547), ('stageb_train_01', 'a', 0.6084069013595581, 0.17733192443847656), ('stageb_train_01', 'b', 0.4687651991844177, 0.5141315460205078), ('stageb_train_02', 'a', 2.253539562225342, -2.142578125), ('stageb_train_02', 'b', 0.11861255764961243, 2.072000503540039), ('stageb_train_03', 'a', 0.05164071545004845, 2.9375133514404297), ('stageb_train_03', 'b', 2.6647846698760986, -2.5926284790039062)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0025155544281006, -0.5453014373779297), ('stageb_train_00', 'b', 0.18325898051261902, 1.6038265228271484), ('stageb_train_01', 'a', 0.6257596015930176, 0.1396465301513672), ('stageb_train_01', 'b', 0.4464055895805359, 0.5750350952148438), ('stageb_train_02', 'a', 2.448228359222412, -2.3578147888183594), ('stageb_train_02', 'b', 0.09711037576198578, 2.282958984375), ('stageb_train_03', 'a', 0.045779336243867874, 3.060945510864258), ('stageb_train_03', 'b', 2.321892738342285, -2.2186546325683594)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

### Target 0.1
- Attempt: `r1-1-7591d5ef5053`; state: `SETTLED`
- Predecessor SHA-256: `ffccb20bf2ceab98c657fc7724e9ead05c047b0cf4662120278460931814f879`
- Candidate SHA-256: `1bbcc6be9049e1f9d8f84a21dde71a9191f8832cef49ced2ffacdaa79617454d`
- Gradient/update artifact identity: `845b6ffa9929598d970c864796a5f9d3e6a452e42396ca3c972d8e6fa41971fe`
- Actual effective displacement: `0.19999992847442627`
- Mean pre/post loss: `0.915067393` → `0.896368817`
- Resource: elapsed `57.79492640600074` s; peak RSS `None`; CPU `113.601832` s
- Settlement: `settlement-r1-1-7591d5ef5053`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 0.9922432899475098, -0.5290260314941406), ('stageb_train_00', 'b', 0.16254624724388123, 1.7344188690185547), ('stageb_train_01', 'a', 0.6084069013595581, 0.17733192443847656), ('stageb_train_01', 'b', 0.4687651991844177, 0.5141315460205078), ('stageb_train_02', 'a', 2.253539562225342, -2.142578125), ('stageb_train_02', 'b', 0.11861255764961243, 2.072000503540039), ('stageb_train_03', 'a', 0.05164071545004845, 2.9375133514404297), ('stageb_train_03', 'b', 2.6647846698760986, -2.5926284790039062)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0025155544281006, -0.5453014373779297), ('stageb_train_00', 'b', 0.18325898051261902, 1.6038265228271484), ('stageb_train_01', 'a', 0.6257596015930176, 0.1396465301513672), ('stageb_train_01', 'b', 0.4464055895805359, 0.5750350952148438), ('stageb_train_02', 'a', 2.448228359222412, -2.3578147888183594), ('stageb_train_02', 'b', 0.09711037576198578, 2.282958984375), ('stageb_train_03', 'a', 0.045779336243867874, 3.060945510864258), ('stageb_train_03', 'b', 2.321892738342285, -2.2186546325683594)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

### Target 0.2
- Attempt: `r1-1-92803335ab1a`; state: `REJECTED`
- Predecessor SHA-256: `b171c9aa7bd4e95a58073532ad939b3c4ca89455bb8c658765fc88ea2b59b724`
- Candidate SHA-256: `1bbcc6be9049e1f9d8f84a21dde71a9191f8832cef49ced2ffacdaa79617454d`
- Gradient/update artifact identity: `845b6ffa9929598d970c864796a5f9d3e6a452e42396ca3c972d8e6fa41971fe`
- Actual effective displacement: `0.19999992847442627`
- Mean pre/post loss: `0.915067393` → `0.896368817`
- Resource: elapsed `58.1886560540006` s; peak RSS `None`; CPU `170.470936` s
- Settlement: `settlement-r1-1-92803335ab1a`
- Orientation pre `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 0.9922432899475098, -0.5290260314941406), ('stageb_train_00', 'b', 0.16254624724388123, 1.7344188690185547), ('stageb_train_01', 'a', 0.6084069013595581, 0.17733192443847656), ('stageb_train_01', 'b', 0.4687651991844177, 0.5141315460205078), ('stageb_train_02', 'a', 2.253539562225342, -2.142578125), ('stageb_train_02', 'b', 0.11861255764961243, 2.072000503540039), ('stageb_train_03', 'a', 0.05164071545004845, 2.9375133514404297), ('stageb_train_03', 'b', 2.6647846698760986, -2.5926284790039062)]
- Orientation post `(id, orientation, loss, margin)`: [('stageb_train_00', 'a', 1.0025155544281006, -0.5453014373779297), ('stageb_train_00', 'b', 0.18325898051261902, 1.6038265228271484), ('stageb_train_01', 'a', 0.6257596015930176, 0.1396465301513672), ('stageb_train_01', 'b', 0.4464055895805359, 0.5750350952148438), ('stageb_train_02', 'a', 2.448228359222412, -2.3578147888183594), ('stageb_train_02', 'b', 0.09711037576198578, 2.282958984375), ('stageb_train_03', 'a', 0.045779336243867874, 3.060945510864258), ('stageb_train_03', 'b', 2.321892738342285, -2.2186546325683594)]
- Reason: accepted/promoted for 0.01, 0.05, 0.10; 0.20 rejected for individual loss degradation.

## Lineage and accounting

The sequence was sequential corrective learning, not a common-point comparison. The 0.01 predecessor was the original R1 checkpoint; 0.05 used the promoted 0.01 candidate; 0.10 used the promoted 0.05 candidate; 0.20 used the promoted 0.10 candidate. Selected checkpoint: `b171c9aa7bd4e95a58073532ad939b3c4ca89455bb8c658765fc88ea2b59b724`. Accepted updates: 3. Charged attempts in the authoritative ledger: 4 successful/rejected scientific attempts in the sequence, plus preserved earlier failed attempts. Current measured actual is `4982.53643695201` s; historical charge `1800` s; outstanding reservation `300.0` s; available `3717.4635630479897` s. Evaluation reserve `600` s. Frozen artifacts and checkpoint were immutable during evaluation.

## Numerical interpretation

The selected checkpoint improved training loss on average and improved several margins, but pair success is conjunctive: both orientations of a factual pair must have positive margins and constitute a complete reversal from the original state. Improvements therefore do not imply factual pair completion. The available final evaluation artifact does not contain a separately executed zero-D result table; zero-D-specific numerical claims beyond the preserved artifact text would be fabrication. Relative to the original Stage B baseline fields, changes are mixed across orientations. The evidence does not isolate whether gains came primarily from raising correct scores or suppressing incorrect scores; both score columns must be compared per row, and the published rows show no uniform mechanism.

## Controls versus scientific outcome

- Controls passed: checkpoint immutability, no optimizer-state mutation, no protected-holdout access, receipt-backed settlement, and protocol/artifact identity checks.
- Scientific criteria failed: training 1/4 and fresh confirmation 0/4 versus required 3/4 each.
- Missing/weak controls: no valid common-point comparison; no preserved zero-D numerical table in the final decision artifact; gradient identity was not originally surfaced as a first-class receipt field; publication omitted one receipt and left several fields null. These are reporting/provenance defects, not grounds to invent replacement measurements.
