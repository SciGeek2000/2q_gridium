# Publication manifest

**December 5, 2026 work block. Closed on December 6, 2026.** This package records existing work. No scientific calculation was run during packaging.

## Evidence and provenance

- [Reference](evidence/reference.json) contains the frozen circuit, pulse, source commit and SHA-256 hashes of the saved upstream files. The saved model NPZ and pulse JSON already live in the upstream tree and are not duplicated here.
- [Carrier results](evidence/carrier_results.json) preserves full-precision endpoint measurements, finite differences, transient summaries, additive contrasts and the computed curvature surrogate. The eleven original final-column archives were individually authenticated and reopened. They are retained with the original research evidence.
- [Preregistrations](evidence/preregistrations.json) contains selected scientific and resource-protocol fields. The DEC05-G criterion was fixed before execution; its saved quantitative failure is retained.
- [Readiness](evidence/readiness.json) contains the A–E verification and resource-stop records. DEC05-A was a read-only audit reported in chat, corroborated here by the pinned Git tree, preservation snapshot and DEC05-C reference verification.
- [Synthetic test receipts](evidence/synthetic_test_receipts.json) records selected test outcomes from the source XML without hostname, absolute paths or timestamps.
- [Source provenance](evidence/source_provenance.json) records the original package-manifest hashes, selected source file hashes, and review-source hashes. All original manifest members were checked before packaging. The numerical payloads were preserved, while private locations, raw archives, full backups and unrelated November records were omitted.

| Task | Original manifest SHA-256 | Members checked |
|---|---|---:|
| DEC05-B | f31c801889791538d42deabb04fa0863642730cd77aa1e7bbe55c4b94dc36df7 | 12 |
| DEC05-C | d0749b1cc208035e72ce169401b5c3462a87facafe432d37e2105dce3647c1de | 12 |
| DEC05-D | 3c3d004c25c5402710eb456f600e2a8d888a1f3322dae092f9187f163e8f52e2 | 3 |
| DEC05-E | 284a534618fdeb23d9ad7d70caa6ea31d23539264aea9267454e59e2425ccddb | 4 |
| DEC05-F | a0576c5bcdb7b9ca19296fd33061d641dc6dfa673e804c88a1c6713c23c7f440 | 33 |
| DEC05-G | 2e63a292d7fd26ebf9b28af04719bc71dc83bc4ec620986b12c3f4b1b2ce4255 | 19 |
| DEC05-H | 225e220eb84cf334862b868ebc0abab762f2a85e4a1f98c0057c77a5dd9f196c | 40 |
| DEC05-I | b5fb1767737b7622f13b69a8869a1b52afd30cbd975a6f0ef149d4de0181287a | 19 |
| DEC05-J | 66034fc90fcdf0d8f3e35a441acd9526f5f9cac5669d811cf446529d0c1168fe | 19 |
| DEC05-K | 58d994bc826d2c7aed911aee181a57b504e6de9133e46b4d6457800a237bd3d0 | 20 |

## Reproducibility

1. Verify the saved upstream files against the hashes in reference.json at the pinned checkpoint.
2. Verify the packaged files with the SHA-256 table below. On macOS run shasum -a 256 on the listed paths.
3. Regenerate the three figures by running python build_summary_figures.py from the report directory with NumPy and Matplotlib. The script reads only packaged numerical and preregistration JSON. The dotted H interpolation in figure 01 is the prior three-point model. Figure 02 compares measured joint results with additive predictions. Figure 03 displays the mixed-stencil finite-interval surrogate. Figures use no new propagation or raw trajectory reconstruction.
4. The DEC05-B and DEC05-E patches are **review only**. At the pinned base in a disposable checkout, use git apply --check with both patches in B/E order. If reviewing the implementation, apply B then E there. The selected synthetic checks are the new phase-covariance and sensitivity tests, together with the bounded upstream synthetic tests noted in the receipts. The physical model tests were outside the synthetic scope. No patch was applied to shared production code. The local LU cleanup and watchdog changes are excluded.

## Published file hashes

This table covers every file in the report directory except this manifest itself.

| File | Bytes | SHA-256 |
|---|---:|---|
| REPORT.md | 18964 | 5b100881117b8508e49d81db149705138bdd17a768050290565cbd71f462f4f6 |
| build_summary_figures.py | 5301 | afbeda8ebb446006e23912d719df5fc51dc963f767e710f5436894b50cb7091f |
| evidence/carrier_results.json | 92633 | e56d7f9c1211a65e26ca1586f09dd8fd4ccf8078aecf8a00c5ccad2d96f6b364 |
| evidence/dec05b_tracking_gauge.patch | 26337 | c020984e0d806622d694f5c7aee9acdeff2f4174e8bc1762eb32f11884ee7ca7 |
| evidence/dec05e_asymmetric_sensitivity.patch | 21484 | 92502bdd2d06488683422034d0807ec08c529f8d0c5408790df1ab0b06512bf2 |
| evidence/preregistrations.json | 25410 | c27a76d05dfe2814cc23a75a470df855ffa9eaa6e3c1f6da93b7bf8a2eaf4a79 |
| evidence/readiness.json | 9655 | ee5032a609d79ec35b852b7470f62ad221e80083d3895a3fa3ecfe3bd5237afd |
| evidence/reference.json | 19785 | 09925b2ce5a815cf2e502acc243af36f60ff91e0af3faa9843dc1b76740da9d7 |
| evidence/source_provenance.json | 12858 | 899d4cfe645e777aeb71b68950db004a98727df61b2c2584704bf1f3f632998b |
| evidence/synthetic_test_receipts.json | 19319 | e6557a8ab72097ca094d2a81f39cf46381c95e290de91d4dc753a95510a11bca |
| figures/01_independent_carriers.png | 74667 | 0c69689f24de31f654749ce73c437e749e34ed9854e099c424832923fc6f7d5e |
| figures/02_correlated_compensation.png | 62352 | e0ca60af78132cc2bc841ed555f8c1c29371f0714c05558db3e35c4b8878d1dc |
| figures/03_frequency_curvature.png | 59779 | 9c73aa0b825d94b915514435e4e082d661e98aed0112bceaa2a3aa4dacd9a3a9 |
