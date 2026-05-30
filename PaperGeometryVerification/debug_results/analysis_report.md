# Paper Geometry Verification Report

- Results file: `PaperGeometryVerification\debug_results\paper_geometry_results.csv`
- Usable rows: `925`
- Label counts: `{0: 482, 1: 443}`

## Metric Distributions

### `geo_discrepancy_score`
- All: n=925, mean=85.84, median=81.23, Q1=68.27, Q3=97.96, min=49.79, max=176.5
- Label 0: n=482, mean=89.09, median=83.12, Q1=68.52, Q3=104.4, min=50.53, max=176.5
- Label 1: n=443, mean=82.29, median=79.43, Q1=68.03, Q3=95.03, min=49.79, max=144.3
- AUC using this metric alone: `0.5563`

### `reliability_score`
- All: n=925, mean=54.52, median=55.18, Q1=50.52, Q3=59.43, min=36.16, max=66.76
- Label 0: n=482, mean=53.77, median=54.61, Q1=48.93, Q3=59.34, min=36.16, max=66.43
- Label 1: n=443, mean=55.34, median=55.73, Q1=51.27, Q3=59.51, min=40.93, max=66.76
- AUC using this metric alone: `0.5563`

### `normalized_width_area`
- All: n=925, mean=0.0899, median=0.0796, Q1=0.06452, Q3=0.1043, min=0.03856, max=0.2489
- Label 0: n=482, mean=0.09607, median=0.08259, Q1=0.06542, Q3=0.1173, min=0.04135, max=0.2489
- Label 1: n=443, mean=0.08319, median=0.07694, Q1=0.06359, Q3=0.09811, min=0.03856, max=0.1908
- AUC using this metric alone: `0.5662`

### `width_area_mm2`
- All: n=925, mean=167, median=147.2, Q1=116.8, Q3=193.9, min=70.99, max=502
- Label 0: n=482, mean=181.1, median=153.1, Q1=121.8, Q3=218.1, min=76.49, max=502
- Label 1: n=443, mean=151.8, median=139.2, Q1=113, Q3=178.2, min=70.99, max=383.2
- AUC using this metric alone: `0.5866`

### `hd95_mm`
- All: n=925, mean=6.836, median=6.865, Q1=6.355, Q3=7.334, min=4.324, max=9.39
- Label 0: n=482, mean=6.889, median=6.886, Q1=6.397, Q3=7.401, min=4.324, max=9.39
- Label 1: n=443, mean=6.779, median=6.835, Q1=6.287, Q3=7.256, min=4.558, max=8.97
- AUC using this metric alone: `0.5377`

### `dmax_mm`
- All: n=925, mean=8.164, median=7.599, Q1=6.935, Q3=8.748, min=4.85, max=16.62
- Label 0: n=482, mean=8.246, median=7.692, Q1=6.961, Q3=9.005, min=4.987, max=16.62
- Label 1: n=443, mean=8.075, median=7.517, Q1=6.904, Q3=8.579, min=4.85, max=16.42
- AUC using this metric alone: `0.5305`

### `out_support_ratio`
- All: n=925, mean=0.7625, median=0.8788, Q1=0.5312, Q3=1, min=0.1026, max=1
- Label 0: n=482, mean=0.7614, median=0.923, Q1=0.5135, Q3=1, min=0.1026, max=1
- Label 1: n=443, mean=0.7638, median=0.8182, Q1=0.5676, Q3=1, min=0.1667, max=1
- AUC using this metric alone: `0.5015`

## Reporting Note

These metrics should be reported as post-hoc geometric plausibility evidence. They are not proof of clinical correctness and should not be presented as a replacement classifier.
