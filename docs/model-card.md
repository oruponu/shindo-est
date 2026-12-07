# Model card: jma-2004-2024-cabinet-office-1

This card describes the model produced by `training.final build`, referred
to below as the final model. The model file has been built and checked, but
has not been released: no trained model is included in this repository or
in any release.

## Model

- **Model ID**: `jma-2004-2024-cabinet-office-1`, feature version 1.
- **Inputs**: an earthquake (hypocenter latitude, longitude, and depth in
  km, and JMA magnitude Mj) and sites (latitude, longitude, and ARV, the
  amplification of peak ground velocity relative to engineering bedrock).
  The library computes 14 features from them (`mj depth qlat qlon slat slon
  log_hypo epi az_sin az_cos log_arv slab_top updip path_frac`), using the
  Slab2 grids of the Pacific slab stored in the model file.
- **Outputs**: for each site, a felt probability from a LightGBM classifier,
  with the offset applied (`probability` in [docs/cli.md](cli.md)); a
  regression value from a LightGBM regressor, before the offset
  (`regression`); and the displayed instrumental intensity (`instrumental`)
  and its JMA class (`class`), derived from both outputs by the hurdle rule.
- **Hurdle rule**: an optional offset (0 by default) is added to the
  regression value and increases the logit of the felt probability by 1.4
  per unit. A site is then classified as felt when this adjusted felt
  probability is at least 0.35. The displayed intensity is the adjusted
  regression value, clamped to a minimum of 0.5 for felt sites and a
  maximum of 0.49 for unfelt sites.
- **Size and speed**: the classifier has 3,296 trees and the regressor
  3,295, with at most 63 leaves per tree. The model file is 15,647,293 bytes.
  Predicting the intensities at the 4,275 stations in operation for one
  earthquake takes 52 ms on a Mac mini (Apple M4): the median of 20 calls to
  `Model.predict` in the Python binding after 3 warm-up calls, with the
  default of one thread per logical CPU (10 threads), including feature
  computation.

## Stages

| Stage | Training | Evaluation | Stations |
|---|---|---|---|
| Tuning | 2004 to 2016 | 2017 to 2019 | about 80% for training, all for evaluation |
| Evaluation model | 2004 to 2019 | 2020 to 2024, once | about 80% for training, all for evaluation |
| Final model | 2004 to 2024 | none | all |

For tuning and evaluation, both the later years and about 20% of the
stations are held out from training. The stations are assigned by a hash of
each station number. The settings were fixed after tuning, before the
evaluation, and were not changed after it.

## Training data

- **Earthquakes**: those from 2004-01-01 to 2024-12-31 in the JMA seismic
  intensity bulletin with a maximum intensity of 3 or more and a JMA magnitude.
  The bulletin classifies a single earthquake as kind A and a group of
  earthquakes close in time that share one set of station records as kind B. A
  group of kind B is kept as one earthquake at its adopted hypocenter only when
  every other hypocenter in the group can be read; every other hypocenter with a
  magnitude is at least 1.0 lower than the adopted magnitude and less than
  100 km from the adopted epicenter; and every hypocenter without a magnitude is
  within 2 s and 5 km of a hypocenter with a magnitude in the group. 5,877
  earthquakes contribute rows. The largest earthquake occurred on 2011-03-11,
  with a magnitude of Mj 8.4 in the bulletin (moment magnitude 9.0). Of these
  earthquakes, 32 are Mj 7 or more, 3 are Mj 8 or more, and 26 are 300 km or
  deeper.
- **Stations**: the stations in the JMA station list (`code_p.dat`) with an
  ARV from the Cabinet Office data; 6,801 stations contribute rows. The
  final model uses every such station, including those held out in the
  evaluation.
- **ARV**: derived from the Cabinet Office's seismic intensity increments on
  a 250 m mesh (minus one sigma) as ARV = 10^(increment / 1.72), rounded to
  3 decimals, and looked up at each station's position in `code_p.dat`,
  which is given in whole minutes.
- **Felt and unfelt rows**: a station that the bulletin lists for an earthquake,
  at intensity 1 or more, contributes a felt row, with its instrumental
  intensity where available. A station in operation that the bulletin does not
  list contributes an unfelt row. Unfelt rows within max(2 x the epicentral
  distance of the farthest felt station, 50 km) of the epicenter are all kept;
  farther ones are sampled at 3% and weighted by 1 / 0.03. A station contributes
  no row for an earthquake when a record of that earthquake at the station is
  left out: in a group of kind B, a record for which another hypocenter with a
  magnitude in the group has a predicted intensity at the station greater than
  or equal to that of the adopted hypocenter minus 0.5; and, in both kinds, a
  record whose peak acceleration occurs more than 5 s before the P wave from the
  adopted hypocenter could arrive. The attenuation relation of Si and Midorikawa
  (1999) is used without a site term and only for this comparison. A group of
  kind B, or an earthquake of kind A from which a record has been left out, is
  then left out when no record of intensity 3 or more remains at a station in
  `code_p.dat`.
- **Suspicious rows**: an unfelt row is suspicious when another station
  within 20 km recorded an instrumental intensity of 2.5 or more, which
  suggests that the unfelt station may have been out of operation rather
  than having experienced shaking below intensity 1. The suspicious rows of
  earthquakes shallower than 150 km are left out. Those of earthquakes at
  150 km or deeper are kept, since a deep earthquake can produce shaking
  below intensity 1 at a station near one that recorded stronger shaking.
- **Size**: 7,886,096 rows, of which 1,033,960 are felt.
- **Source files**: identified by their SHA-256 in
  [training/SHA256SUMS](../training/SHA256SUMS), which
  `training.sources fetch`, `training.arv`, and `training.dataset` check
  before reading them.

## Training

- **LightGBM**: version 4.7.0, `learning_rate` 0.05, `num_leaves` 63,
  `min_data_in_leaf` 200, `feature_fraction` 0.9, `bagging_fraction` 0.8
  with `bagging_freq` 1, `seed` 0, and `deterministic`. Both models are
  constrained to be non-decreasing in `mj` and non-increasing in `log_hypo`
  and `epi`, with the other features held fixed.
- **Classifier**: trained on every row, with the sampling weights.
  `max_delta_step` is 20, so that one tree moves the logit by at most 1.0.
- **Regressor**: trained on the felt rows with an instrumental intensity,
  each weighted by its observed JMA class: 2 for intensity 1, rising by 1
  for each class (1, 2, 3, 4, 5 lower, 5 upper, 6 lower, 6 upper, and 7)
  to 10 for intensity 7.
- **Selection**: these settings were manually selected on 2026-11-30 from
  the variants evaluated in the tuning stage (`training.tuning`), before
  any earthquake from 2020 onward was evaluated. The hurdle threshold
  (0.35) and logit slope (1.4) were selected by the rules defined in
  `training.evaluate` on the same data; the floor of 0.5 and the ceiling of
  0.49 are fixed by the boundary of intensity 1.
- **Early stopping**: 10% of the earthquakes are set aside for validation,
  and training stops after 100 rounds without improvement in binary log
  loss (classifier) or L2 (regressor), with a cap of 3,000 rounds.
- **Boosting rounds**: for the final model, the best iterations were 2,996
  for the classifier and 2,995 for the regressor, so training was limited
  by the round cap rather than early stopping. The models were then
  retrained on their full training datasets with 10% more boosting rounds:
  3,296 and 3,295.

## Evaluation

The final model was trained on the full 2004 to 2024 dataset and has not
been independently evaluated. The results below are from a separate
evaluation model, trained with the same settings on the earthquakes from
2004 to 2019 at about 80% of the stations (5,168,618 rows, including those
of the validation earthquakes). Unlike the final model, it was not
retrained: it kept the trees up to the best iterations found by early
stopping (2,999 and 2,114), so the 10% of the earthquakes used for
validation were not used to fit the trees. It was evaluated once on the 1,148
earthquakes from 2020 to 2024 (1,435,267 rows). The evaluation data use
the same suspicious-row filtering as the training data, and the metrics
below are computed on them, except that the maximum displayed intensity of
each earthquake is taken over every candidate station, as described below.
In the Stations column, "held out" means the roughly 20% of the stations
excluded from training, "trained" the others, and "all" both. The offset is
the `offset` option of [docs/cli.md](cli.md).

| Offset | Stations | Felt rows | Bias | RMSE | RMSE 3.5+ | Capture 4.5+ | ETS | POD | FAR | Max bias | Max RMSE | Max under |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | trained | 141,092 | -0.019 | 0.434 | 0.608 | 0.609 | 0.684 | 0.858 | 0.215 | -0.224 | 0.554 | 0.397 |
| 0.0 | held out | 36,435 | -0.032 | 0.508 | 0.691 | 0.602 | 0.642 | 0.822 | 0.239 | -0.127 | 0.680 | 0.332 |
| 0.0 | all | 177,527 | -0.022 | 0.450 | 0.625 | 0.608 | 0.675 | 0.850 | 0.220 | -0.345 | 0.594 | 0.470 |
| 0.2 | trained | 141,092 | 0.170 | 0.482 | 0.517 | 0.705 | 0.675 | 0.884 | 0.247 | -0.024 | 0.507 | 0.242 |
| 0.2 | held out | 36,435 | 0.152 | 0.549 | 0.603 | 0.742 | 0.636 | 0.849 | 0.267 | 0.072 | 0.677 | 0.243 |
| 0.2 | all | 177,527 | 0.166 | 0.496 | 0.535 | 0.712 | 0.667 | 0.877 | 0.251 | -0.145 | 0.506 | 0.307 |

- **Felt rows**, **Bias**, and **RMSE**: the felt rows with an instrumental
  intensity, and the bias and RMSE of the displayed minus the observed
  intensity over them. **RMSE 3.5+** is over those observed at 3.5 or more
  (3,833 rows across all stations), and **Capture 4.5+** is the share of the
  rows observed at 4.5 or more (497) that are displayed at 4.5 or more.
- **ETS**, **POD**, and **FAR**: the equitable threat score, the probability
  of detection, and the false alarm ratio for classifying sites as felt
  (displayed intensity of 0.5 or more), against the observed felt and
  unfelt labels. The rows are weighted so that each sampled unfelt row
  stands for the rows it was sampled from.
- **Max bias**, **Max RMSE**, and **Max under**: the bias and RMSE of the
  maximum displayed minus the maximum observed intensity of each
  earthquake, and the share of earthquakes whose maximum displayed
  intensity is in a lower class than the maximum observed. Both maxima are
  taken within each group of stations. The displayed maximum is taken over
  every candidate station of the group: every station that could have
  recorded the earthquake, including those whose rows were left out as
  suspicious. Only the earthquakes with an observed intensity in the group
  are counted: 1,101 for trained, 1,091 for held out, and 1,145 for all.
- **Calibration**: at offset 0, the weighted sum of the predicted felt
  probabilities is 0.995 times the weighted number of observed felt rows
  across all stations, and 0.983 times at the held-out stations. At
  held-out stations, the probabilities are too extreme: the weighted mean
  predicted probability exceeds the weighted observed felt proportion in
  every bin from 0.5 upward, with the largest difference in the bin from
  0.8 to 0.9 (0.854 vs. 0.801). In the bins from 0.1 to 0.4, the mean
  predicted probability falls below the observed felt proportion.

## Limitations

Unless stated otherwise, the numbers are for the evaluation model at offset
0 across all stations, not for the final model.

- **Scope**: the model was trained and evaluated only on earthquakes with a
  maximum intensity of 3 or more, and its accuracy for smaller ones is not
  known. It uses a point-source representation without accounting for
  fault extent; it incorporates only the Pacific slab geometry, not the
  Philippine Sea slab; and it expects the ARV derived from the Cabinet
  Office data as above.
- **Unfelt labels**: a station missing from the bulletin is labeled unfelt,
  although it may have been out of operation or failed to report. The
  suspicious-row filtering reduces, but does not eliminate, this label
  noise.
- **Strong shaking**: intensities observed at 3.5 or more are underestimated
  by 0.359 on average, and 56% of them are displayed in a lower class. The
  maximum intensity of an earthquake is underestimated by 0.345 on average
  and displayed in a lower class for 47% of the earthquakes. An offset of
  0.2 reduces these underestimates, at the cost of overestimating the class
  of weak shaking more often (23% of the rows observed below 2.5, compared
  with 12% at offset 0; not in the table).
- **Deep earthquakes**: at 300 km or deeper, bias -0.226 and RMSE 0.568
  (4,523 rows).
- **Distant sites**: at 300 km or more from the epicenter, bias -0.207 and
  RMSE 0.513 (14,580 rows).
- **Large earthquakes**: at Mj 7 or more, RMSE 0.505 (3,915 rows); from Mj 6
  to below 7, bias -0.090. The training data contain few large earthquakes
  (above). Mj enters only the `mj` feature, and tree-based models cannot
  extrapolate beyond their learned split thresholds, so above the largest
  Mj in the training data (8.4) the predictions do not change with Mj.
- **Earthquakes in the training data**: estimates for the earthquakes from
  2004 to 2024 in the training data may be more accurate than those for
  unseen earthquakes, and should not be taken as evidence of how the model
  generalizes. Generalization to unseen stations is a separate matter: the
  evaluation shows higher errors at held-out stations than at stations
  included in training (RMSE 0.508 vs. 0.434).
- **Earthquakes unlike the training data**: in an earlier comparison on
  2004 to 2019 that held out one region at a time, the models trained
  without the Izu region (31 earthquakes) strongly underestimated the
  intensities of its earthquakes, with a bias of about -0.97 and an RMSE of
  1.267 at the held-out stations, and gave a displayed intensity of 4.5 or
  more to none of the 5 rows with an observed intensity of 4.5 or more.
  Those models used other settings, but earthquakes and sites with no
  similar examples in the training data, such as deep earthquakes around
  the Izu and Bonin Islands and sites on remote islands, remain a weakness.

## Uses to avoid

The model is intended for research and visualization only. Its outputs are
estimates, not official earthquake information or earthquake predictions.
It is not intended for ground-motion forecasting services or other
safety-critical applications. Users must comply with applicable laws and
regulations, including Japan's Meteorological Service Act. Under Article 17
of the Act, providing forecasting services for earthquake ground motion
requires a license from the Director-General of the Japan Meteorological
Agency (JMA).

## Sources

- **JMA**: the earthquakes, the stations, and the intensities come from the
  JMA seismic intensity bulletin and station list. Source: Japan
  Meteorological Agency website
  (https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html), edited.
  The dataset statistics and evaluation results in this card were obtained
  using these data.
- **Cabinet Office**: the ARV is derived from data of the Cabinet Office's
  study group on the model of earthquakes directly beneath the Tokyo
  metropolitan area (https://www.geospatial.jp/ckan/dataset/1312), edited.
- **Slab2**: Hayes, G., 2018, Slab2 - A Comprehensive Subduction Zone
  Geometry Model: U.S. Geological Survey data release,
  https://doi.org/10.5066/F7PV6JNV
