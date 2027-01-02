# Model card: jma-2004-2024-no-arv-1 and jma-2004-2024-station-term-1

This card describes the training, evaluation, and limitations of the two
published models, `jma-2004-2024-no-arv-1` and
`jma-2004-2024-station-term-1`, and outlines an unpublished model at the end.

## Published models

- **The no-ARV model**, `jma-2004-2024-no-arv-1`, is published in the release
  [model/jma-2004-2024-no-arv-1](https://github.com/oruponu/shindo-est/releases/tag/model/jma-2004-2024-no-arv-1)
  and was produced by `training.final build --profile no-arv`.
- **The station-term model**, `jma-2004-2024-station-term-1`, is published in
  the release
  [model/jma-2004-2024-station-term-1](https://github.com/oruponu/shindo-est/releases/tag/model/jma-2004-2024-station-term-1)
  and was produced by `training.final build --profile station-term`. In
  addition to the location of a site, it uses a station term, which estimates
  how the intensities recorded at a station typically differ from those at
  nearby stations.

The demo page at https://shindo-est.oruponu.net can show the predictions of both
models.

Use the station-term model for predictions at stations in its table of station
terms, and the no-ARV model for all other sites; see
[Limitations of the station-term model](#limitations-of-the-station-term-model).

The sections from [Model](#model) to
[Limitations of the no-ARV model](#limitations-of-the-no-arv-model) describe the
no-ARV model, which they call the final model. The section
[Model with station terms](#model-with-station-terms) describes how the
station-term model differs, and gives its evaluation and limitations.
[Uses to avoid](#uses-to-avoid) and [Sources](#sources) apply to both models.
A model that uses the ARV in its predictions has been built with the same
settings but has not been published; it is described at the end.

## Model

- **Model ID**: `jma-2004-2024-no-arv-1`, feature version 1.
- **Inputs**: an earthquake (hypocenter latitude, longitude, and depth in
  km, and JMA magnitude Mj) and sites (latitude and longitude). The library
  also takes the ARV of each site, the amplification factor of peak ground
  velocity relative to engineering bedrock, and computes 14 features (`mj
  depth qlat qlon slat slon log_hypo epi az_sin az_cos log_arv slab_top
  updip path_frac`), using the Slab2 grids of the Pacific slab stored in the
  model file. Every site was assigned an ARV of 1.0 during training, so
  `log_arv` was zero for every row. Neither the classifier nor the regressor
  splits on this feature, so an ARV supplied for a site does not affect the
  prediction.
- **Outputs**: for each site, a felt probability from a LightGBM classifier,
  with the offset applied (`probability` in [docs/cli.md](cli.md)); a
  regression value from a LightGBM regressor, before the offset
  (`regression`); and the displayed instrumental intensity (`instrumental`)
  and its JMA class (`class`), derived from both outputs by the hurdle rule.
  Felt means that a site records intensity 1 or more (in training, that the
  bulletin lists the station), not that a person feels the shaking.
- **Hurdle rule**: an optional offset (0 by default) is added to the regression
  value, and 1.4 times the offset is added to the logit of the felt probability.
  A site is then classified as felt when this adjusted felt probability is at
  least 0.35. The displayed intensity is the adjusted regression value, clamped
  to a minimum of 0.5 for felt sites and a maximum of 0.49 for unfelt sites.
- **Size and speed**: the classifier has 3,299 trees and the regressor 3,286,
  with at most 63 leaves per tree. The model file is 15,640,898 bytes. For one
  earthquake, predicting the intensities at the 4,361 stations in operation
  takes 51 ms on a Mac mini (Apple M4): the median of 20 calls to
  `Model.predict` in the Python binding after 3 warm-up calls, with the default
  of one thread per logical CPU (10 threads), including feature computation.

## Stages

| Stage | Training | Evaluation | Stations |
|---|---|---|---|
| Tuning | 2004 to 2016 | 2017 to 2019 | about 80% for training, all for evaluation |
| Evaluation model | 2004 to 2019 | 2020 to 2024, once | about 80% for training, all for evaluation |
| Final model | 2004 to 2024 | none | all |

For tuning and evaluation, both the later years and about 20% of the stations
are held out from training. The held-out stations are chosen by a hash of each
station number. The settings were fixed after tuning, and none of them was
chosen based on evaluation results for the earthquakes from 2020 onward.
Some data-filtering thresholds, however, were chosen by examining the
records from all years, as described under Training data.

## Training data

- **Earthquakes**: those from 2004-01-01 to 2024-12-31 in the JMA seismic
  intensity bulletin with a maximum intensity of 3 or more and a JMA magnitude.
  The bulletin classifies a single earthquake as kind A and a group of
  earthquakes close in time that share one set of station records as kind B. A
  group of kind B is kept as one earthquake at its adopted hypocenter only when
  every other hypocenter in the group can be read; every other hypocenter with a
  magnitude has a magnitude at least 1.0 lower than the adopted magnitude and is
  less than 100 km from the adopted epicenter; and every hypocenter without a
  magnitude is within 2 s and 5 km of a hypocenter with a magnitude in the
  group. 5,951 earthquakes contribute rows. The largest earthquake occurred on
  2011-03-11, with a JMA magnitude of 8.4 in the bulletin (moment magnitude
  9.0). Of these earthquakes, 36 had Mj values of 7 or more, 3 had Mj values
  of 8 or more, and 26 occurred at depths of 300 km or more.
- **Stations**: the stations in the JMA station list (`code_p.dat`) inside the
  first-order meshes; 6,941 stations contribute rows. The final model uses
  every such station, including those held out in the evaluation.
- **ARV**: 1.0 for every station, from a table written from the station list
  alone (`training.arv --uniform`).
- **Felt and unfelt rows**: a station that the bulletin lists for an earthquake,
  at intensity 1 or more, contributes a felt row, with its instrumental
  intensity where available. A station in operation that the bulletin does not
  list contributes an unfelt row. Unfelt rows within max(2 x the epicentral
  distance of the farthest felt station, 50 km) of the epicenter are all kept;
  farther ones are sampled at a rate of 3% and given a weight of 1 / 0.03. If a
  station's record of an earthquake is left out, no row is generated for that
  earthquake-station pair. In a group of kind B, a record is left out when the
  predicted intensity at the station from another hypocenter with a magnitude
  in the group is greater than or equal to that from the adopted hypocenter
  minus 0.5. In both kinds, a record is also left out when its peak
  acceleration occurs more than 5 s before the P wave from the adopted
  hypocenter could arrive. The attenuation relation of Si and Midorikawa
  (1999) is used without a site term and only for this comparison. The
  thresholds used in the rules for groups of kind B, in this item and the
  Earthquakes item, were chosen by examining the records of all years,
  including those from 2020 to 2024, against that relation, not against this
  model. A group of kind B, or an earthquake of kind A from which a record
  has been left out, is then excluded if no record of intensity 3 or more
  remains at any station listed in `code_p.dat`.
- **Suspicious rows**: an unfelt row is suspicious when another station
  within 20 km recorded an instrumental intensity of 2.5 or more, which
  suggests that the unfelt station may have been out of operation rather
  than having experienced shaking below intensity 1. The suspicious rows of
  earthquakes shallower than 150 km are left out. Those of earthquakes at
  150 km or deeper are kept, since a deep earthquake can produce shaking
  below intensity 1 at a station near one that recorded stronger shaking.
- **Size**: 8,141,059 rows, of which 1,071,622 are felt.
- **Source files**: identified by their SHA-256 hashes listed in
  [training/SHA256SUMS](../training/SHA256SUMS). `training.sources fetch`,
  `training.arv`, and `training.dataset` verify these hashes before the files
  are read.

## Training

- **LightGBM**: version 4.7.0, `learning_rate` 0.05, `num_leaves` 63,
  `min_data_in_leaf` 200, `feature_fraction` 0.9, `bagging_fraction` 0.8
  with `bagging_freq` 1, `seed` 0, and `deterministic`. Both the classifier
  and the regressor are constrained to be non-decreasing in `mj` and
  non-increasing in `log_hypo` and `epi`, with the other features held fixed.
- **Classifier**: trained on every row, with the sampling weights.
  `max_delta_step` is 20, which limits the change in the logit from each tree
  to at most 1.0 in magnitude.
- **Regressor**: trained on the felt rows with an instrumental intensity,
  each weighted by its observed JMA class: 2 for intensity 1, rising by 1
  for each class (1, 2, 3, 4, 5 lower, 5 upper, 6 lower, 6 upper, and 7)
  to 10 for intensity 7.
- **Selection**: these settings were manually selected on 2026-11-30 from the
  variants evaluated in the tuning stage (`training.tuning`) with the ARV
  described at the end, before any model was evaluated on any earthquake from
  2020 onward, and were not selected again for this model. The hurdle
  threshold (0.35) and logit slope (1.4) were selected by the rules defined in
  `training.evaluate` using the results of the tuning stage of this model,
  with an ARV of 1.0; the floor of 0.5 and the ceiling of 0.49 are fixed
  based on the lower boundary of JMA intensity 1.
- **Early stopping**: 10% of the earthquakes are set aside for validation,
  and training stops after 100 rounds without improvement in binary log
  loss (classifier) or L2 (regressor), with a maximum of 3,000 boosting rounds.
- **Boosting rounds**: for the final model, the best iterations were 2,999 for
  the classifier and 2,987 for the regressor, so training was limited by that
  maximum rather than early stopping. The models were then retrained on their
  full training datasets with 10% more boosting rounds: 3,299 and 3,286.

## Evaluation of the no-ARV model

The final model was trained on the full 2004 to 2024 dataset and has not been
independently evaluated. The results below are from a separate evaluation model,
trained with the same settings on the earthquakes from 2004 to 2019 at about 80%
of the stations (5,290,159 rows, including those of the validation earthquakes).
Unlike the final model, the evaluation model was not retrained. It retained
the trees up to the best iterations found by early stopping (2,420 for the
classifier and 1,593 for the regressor), so the 10% of the earthquakes set
aside for validation were not used to fit the trees. It was evaluated
once on the 1,182 earthquakes from 2020 to 2024 (1,534,663 rows). The evaluation
data use the same suspicious-row filtering as the training data, and the metrics
below are computed on them, except that the maximum displayed intensity of each
earthquake is taken over every candidate station, as described below. In the
Stations column, "held out" means the roughly 20% of the stations excluded from
training, "trained" the others, and "all" both. The offset is the `offset`
option of [docs/cli.md](cli.md).

| Offset | Stations | Felt rows | Bias | RMSE | RMSE 3.5+ | Capture 4.5+ | ETS | POD | FAR | Max bias | Max RMSE | Max under |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | trained | 155,624 | -0.014 | 0.452 | 0.634 | 0.562 | 0.680 | 0.854 | 0.217 | -0.240 | 0.584 | 0.418 |
| 0.0 | held out | 40,196 | -0.020 | 0.509 | 0.684 | 0.556 | 0.641 | 0.828 | 0.244 | -0.146 | 0.624 | 0.341 |
| 0.0 | all | 195,820 | -0.015 | 0.464 | 0.645 | 0.561 | 0.672 | 0.849 | 0.223 | -0.357 | 0.570 | 0.492 |
| 0.2 | trained | 155,624 | 0.176 | 0.501 | 0.519 | 0.644 | 0.671 | 0.882 | 0.250 | -0.040 | 0.534 | 0.255 |
| 0.2 | held out | 40,196 | 0.166 | 0.553 | 0.574 | 0.652 | 0.635 | 0.857 | 0.274 | 0.053 | 0.609 | 0.241 |
| 0.2 | all | 195,820 | 0.174 | 0.512 | 0.531 | 0.646 | 0.663 | 0.877 | 0.254 | -0.157 | 0.471 | 0.311 |

- **Felt rows**, **Bias**, and **RMSE**: the number of felt rows with an
  instrumental intensity, and the mean error (bias) and root mean squared
  error (RMSE) over those rows, where the error is the displayed intensity
  minus the observed intensity. **RMSE 3.5+** is over those observed at
  3.5 or more (5,446 rows across all stations), and **Capture 4.5+** is the
  share of the rows observed at 4.5 or more (938) that are displayed at 4.5 or
  more.
- **ETS**, **POD**, and **FAR**: the equitable threat score, the probability
  of detection, and the false alarm ratio for classifying sites as felt
  (displayed intensity of 0.5 or more), against the observed felt and
  unfelt labels. The rows are weighted so that each sampled unfelt row
  stands for the rows it was sampled from.
- **Max bias**, **Max RMSE**, and **Max under**: the bias and RMSE of the
  per-earthquake errors (maximum displayed minus maximum observed intensity),
  and the share of earthquakes whose maximum displayed intensity is in a lower
  class than the maximum observed. Both maxima are taken within each group of
  stations. The displayed maximum is taken over every candidate station of the
  group: every station that could have recorded the earthquake, including those
  whose rows were left out as suspicious and those whose records were left out
  under Felt and unfelt rows. Only earthquakes with an observed intensity at a
  station in the group are counted: 1,171 for trained, 1,124 for held out,
  and 1,182 for all.
- **Calibration**: at offset 0, the weighted sum of the predicted felt
  probabilities is 0.995 times the weighted number of observed felt rows across
  all stations, and 0.997 times at the held-out stations. At held-out stations,
  the probabilities are too extreme: the weighted mean predicted probability
  exceeds the weighted observed proportion of felt rows in every bin from 0.5
  upward, with the largest difference in the bin from 0.8 to 0.9 (0.854 vs.
  0.808). In the bins from 0.1 to 0.4, the mean predicted probability falls
  below the observed proportion of felt rows.

## Limitations of the no-ARV model

Unless stated otherwise, the numbers are for the evaluation model at offset
0 across all stations, not for the final model.

- **Scope**: training and evaluation were limited to earthquakes with a maximum
  intensity of 3 or more, and the model's accuracy for earthquakes with a lower
  maximum intensity is not known. It uses a point-source representation without
  accounting for fault extent, and it incorporates only the Pacific slab
  geometry, not the Philippine Sea slab.
- **Site conditions**: the model does not use any explicit measure of site
  amplification. It can account for local site conditions only indirectly,
  through spatial patterns learned from the station coordinates in the
  training data.
- **Unfelt labels**: a station missing from the bulletin is labeled unfelt,
  although it may have been out of operation or failed to report. The
  suspicious-row filtering reduces, but does not eliminate, this label
  noise.
- **Strong shaking**: intensities observed at 3.5 or more are underestimated by
  0.433 on average, and 62% of them are displayed in a lower class. The maximum
  intensity of an earthquake is underestimated by 0.357 on average and displayed
  in a lower class for 49% of the earthquakes. An offset of 0.2 reduces this
  underestimation, at the cost of overestimating the intensity class of weak
  shaking more often (25% of the rows observed below 2.5, compared with 13%
  at offset 0; not in the table).
- **Deep earthquakes**: at 300 km or deeper, bias -0.229 and RMSE 0.560
  (4,545 rows).
- **Distant sites**: at 300 km or more from the epicenter, bias -0.215 and
  RMSE 0.535 (18,671 rows).
- **Large earthquakes**: at Mj 7 or more, bias -0.147 and RMSE 0.577
  (9,193 rows). The training data contain few large earthquakes (above). Mj
  is used only in the `mj` feature, and tree-based models cannot extrapolate
  beyond their learned split thresholds, so above the largest Mj in the
  training data (8.4) the predictions do not change with Mj.
- **Earthquakes in the training data**: estimates for the earthquakes from 2004
  to 2024 in the training data may be more accurate than those for unseen
  earthquakes, and should not be taken as evidence of how the model generalizes.
  Generalization to unseen stations is a separate matter: the evaluation shows
  higher errors at held-out stations than at stations included in training
  (RMSE 0.509 vs. 0.452).
- **Earthquakes unlike the training data**: in an earlier comparison using
  data from 2004 to 2019 that held out one region at a time, the models
  trained without the Izu region (31 earthquakes) strongly underestimated the
  intensities of its earthquakes, with a bias of about -0.97 and an RMSE of
  1.267 at the held-out stations, and none of the five rows with an observed
  intensity of 4.5 or more had a displayed intensity of 4.5 or more. Those
  models used ARV and other settings, but earthquakes and sites with no
  similar examples in the training data, such as deep earthquakes around the
  Izu and Bonin Islands and sites on remote islands, remain a weakness.

<a id="model-with-station-terms"></a>

## Model with station terms: jma-2004-2024-station-term-1

The station-term model was trained and evaluated in the same stages as the
no-ARV model, on the same rows and with the same settings. The sections from
[Model](#model) to [Training](#training) apply to it too, except for the
following differences:

- **Station term**: an estimate of the typical difference between the
  instrumental intensity at a station and the intensity expected there from
  the records of other stations within 35 km. A positive value means that the
  station typically records a higher intensity than expected. For each
  earthquake, the expected intensity is a weighted mean of the intensities at
  those stations, adjusted for differences in attenuation due to distance from
  the source, with an unfelt observation counted as 0.20. The station term is
  the weighted mean of the clipped differences, shrunk toward zero, so a
  station with few observations has a term near zero.
  [training/station_term.py](../training/station_term.py) gives the full
  definition.
- **Inputs**: feature version 2. The station term replaces `log_arv` among the
  14 features, and the other 13 are the same. The model does not use the ARV,
  so an ARV supplied for a site does not affect the prediction.
- **Table of station terms**: the model file contains a table of station terms
  for 6,899 stations, indexed by station number. The terms range from -0.974 to
  0.970. The table covers 4,279 of the 4,361 stations in operation. The library
  can look up a term by station number (`station_term` in the Python binding)
  and returns 0 for a number that is not in the table. The caller then passes
  the returned value as the station term of the site, or 0 if the site is not a
  station; see [README.md](../README.md#model-files).
- **Cross-fitting**: the training earthquakes are split into five folds, and
  each training row uses a term computed from the other four folds, so no
  record contributes to the term that its own row uses. For early stopping,
  the terms are computed without the validation earthquakes. For retraining,
  they are computed again in the same way from all training rows. The table in
  the model file holds the terms computed from all five folds.
- **Hurdle rule**: the logit slope is 1.5 instead of 1.4. It was selected by
  the same rules, using the results of the tuning stage of this model.
- **Boosting rounds, size, and speed**: the best iterations were 2,999 for the
  classifier and 3,000 for the regressor, so the maximum of 3,000 limited the
  training of this model too. The retrained classifier has 3,299 trees and the
  regressor 3,300. The model file is 15,782,656 bytes, and predicting the
  intensities at the 4,361 stations in operation takes 50 ms, measured in the
  same way as above, excluding the lookup of the station terms.

### Evaluation of the station-term model

Like the no-ARV model, the distributed station-term model was trained on the
full 2004 to 2024 dataset and has not been independently evaluated on unseen
earthquakes. The results below are from a separate evaluation model, trained
on the same 5,290,159 rows as the evaluation model above and evaluated once on
the same 1,182 earthquakes from 2020 to 2024 (1,534,663 rows). It has 1,492
trees in the classifier and 764 in the regressor. Its station terms were
computed from 4,293 earthquakes from 2004 to 2019, without the 476 validation
earthquakes, and 5,048 stations have a term.

No held-out station has a term in this evaluation, so the model used 0 for all
of them. The held-out rows therefore show how the model performs at a site
without a term. Some of the trained stations have no term either, for example
because they have no rows from 2004 to 2019.

The table compares the two evaluation models at offset 0. The columns are
defined as above, and the numbers of felt rows are the same.

| Stations | Model | Bias | RMSE | RMSE 3.5+ | Capture 4.5+ | ETS | Max bias | Max RMSE | Max under |
|---|---|---|---|---|---|---|---|---|---|
| trained | no-ARV | -0.014 | 0.452 | 0.634 | 0.562 | 0.680 | -0.240 | 0.584 | 0.418 |
| trained | station-term | -0.007 | 0.439 | 0.616 | 0.563 | 0.691 | -0.180 | 0.550 | 0.357 |
| held out | no-ARV | -0.020 | 0.509 | 0.684 | 0.556 | 0.641 | -0.146 | 0.624 | 0.341 |
| held out | station-term | -0.069 | 0.509 | 0.732 | 0.567 | 0.642 | -0.200 | 0.686 | 0.375 |
| all | no-ARV | -0.015 | 0.464 | 0.645 | 0.561 | 0.672 | -0.357 | 0.570 | 0.492 |
| all | station-term | -0.020 | 0.454 | 0.642 | 0.564 | 0.680 | -0.302 | 0.545 | 0.435 |

The next table gives the differences in RMSE and ETS (station-term minus
no-ARV, computed before rounding), with 95% bootstrap intervals from 3,000
resamples of whole earthquakes. The evaluation gives no intervals for the other
measures.

| Stations | RMSE difference | 95% interval | ETS difference | 95% interval |
|---|---|---|---|---|
| trained | -0.012 | -0.016 to -0.009 | 0.011 | 0.008 to 0.014 |
| held out | 0.000 | -0.004 to 0.004 | 0.001 | -0.002 to 0.004 |
| all | -0.010 | -0.013 to -0.006 | 0.009 | 0.006 to 0.011 |

The station-term model has a lower RMSE and a higher ETS at the trained stations
and across all stations. At the held-out stations, neither measure shows a clear
difference, but the station-term model underestimates the intensities more (bias
-0.069 vs. -0.020), and its errors for strong shaking and for the maximum
intensities are larger, as described below. Across all stations, the RMSE at
depths of 300 km or more is lower (0.505 vs. 0.560, 4,545 rows), and the RMSE at
depths of at least 150 km but less than 300 km is slightly higher (0.465 vs.
0.460, 1,226 rows).

### Limitations of the station-term model

The limitations above also apply to this model, with different numbers, except
that at stations with a term, the term gives the model a measure of how the
station differs from the stations around it. The numbers below are for the two
evaluation models at offset 0, not for the distributed models.

- **Sites without a station term**: at arbitrary sites and at stations that are
  not in the table, such as those added after 2024 and those whose records could
  not be compared with records from other stations within 35 km, the no-ARV
  model is the better choice, especially for strong shaking. At the held-out
  stations, the station-term model underestimates observed intensities of at
  least 2.5 but less than 3.5 by 0.416 on average, compared with 0.344 for the
  no-ARV model (4,122 rows). For observed intensities of 3.5 or more, the
  corresponding figures are 0.487 and 0.432 (1,130 rows). The RMSE over the rows
  observed at 3.5 or more is 0.732, compared with 0.684. The nearly identical
  RMSEs over all felt rows (both 0.509 after rounding) mask this difference
  because most of these rows have observed intensities below 2.5. The RMSE of
  the maximum intensity of each earthquake is also higher (0.686 vs. 0.624),
  while the capture of rows observed at 4.5 or more is about the same (0.567 vs.
  0.556, 187 rows).
- **Large earthquakes**: at Mj 7 or more, the RMSE across all stations is 0.594,
  compared with 0.577 for the no-ARV model (9,193 rows from only 6
  earthquakes). It is also higher at the trained stations alone (0.580 vs.
  0.568, 7,358 rows). Across all stations, the bias is -0.147 for both models.
- **Strong shaking**: across all stations, intensities observed at 3.5 or more
  are still underestimated by 0.427 on average, and 61% of them are displayed
  in a lower class.
- **Earthquakes in the training data**: the terms in the table were computed
  from the records of the earthquakes from 2004 to 2024. Estimates for these
  earthquakes therefore use their own records through the station terms as well
  as through the trees.

## Uses to avoid

The models are intended for research and visualization only. Their outputs are
estimates, not official earthquake information or earthquake predictions.
They are not intended for ground-motion forecasting services or other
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
  The station terms in the station-term model file, and the dataset statistics
  and evaluation results in this card, were obtained using these data.
- **Slab2**: Hayes, G., 2018, Slab2 - A Comprehensive Subduction Zone
  Geometry Model: U.S. Geological Survey data release,
  https://doi.org/10.5066/F7PV6JNV

## Unpublished model: jma-2004-2024-cabinet-office-1

`training.final build` without `--profile` builds a model that also uses
the ARV of each site. It has been built and checked but has not been
published: its ARV is derived from data of the Cabinet Office's study group
on the model of earthquakes directly beneath the Tokyo metropolitan area
(https://www.geospatial.jp/ckan/dataset/1312), edited, and neither the ARV
values nor the underlying data are distributed with this project. The
results below were obtained from separate runs and are not directly
comparable with those reported above, because this model was trained and
evaluated on a different set of stations from the published models.

- **ARV**: derived from the Cabinet Office's seismic intensity increments on a
  250 m mesh (minus one sigma) as ARV = 10^(increment / 1.72), rounded to three
  decimal places, and looked up at each station's coordinates in `code_p.dat`,
  which are given in whole arcminutes. Only the stations with an ARV are used;
  6,801 of them contribute rows (8,029,358 rows, of which 1,063,889 are felt,
  from the same 5,951 earthquakes).
- **Differences from the no-ARV model**: the same settings, with a logit slope
  of 1.5 in the hurdle rule. The classifier has 3,298 trees and the regressor
  3,296. The model file is 15,663,453 bytes, and predicting the intensities at
  the 4,275 stations in operation that have an ARV takes 53 ms, measured in
  the same way as above.
- **Evaluation**: an evaluation model trained on 2004 to 2019 (5,220,897 rows;
  2,881 and 1,119 trees) was evaluated once on the 1,182 earthquakes from 2020
  to 2024 (1,513,377 rows), at offset 0:

| Stations | Felt rows | Bias | RMSE | RMSE 3.5+ | Capture 4.5+ | ETS | Max bias | Max RMSE | Max under |
|---|---|---|---|---|---|---|---|---|---|
| trained | 154,319 | -0.002 | 0.447 | 0.638 | 0.568 | 0.689 | -0.254 | 0.569 | 0.421 |
| held out | 39,685 | -0.016 | 0.508 | 0.692 | 0.601 | 0.646 | -0.149 | 0.677 | 0.343 |
| all | 194,004 | -0.005 | 0.460 | 0.650 | 0.574 | 0.680 | -0.375 | 0.612 | 0.498 |
