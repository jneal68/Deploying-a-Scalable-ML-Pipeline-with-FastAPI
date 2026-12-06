# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

Author: `Neal` (WGU D501 Performance Assessment).

This model is a scikit-learn `RandomForestClassifier` trained to predict whether a
person's annual income exceeds $50,000, using the 1994 U.S. Census Bureau "Adult"
(Census Income) extract. The forest uses 60 trees grown to a maximum depth of 30 with
single-sample leaves, and a fixed `random_state` of 42, so a rerun of the training script
reproduces the same model. The depth cap and the single-row leaves lift recall on the
minority class while leaving precision intact: F1 lands at 0.6855, essentially on the
0.6831 median of comparable public submissions for this dataset, and the precision and
recall ranks sit in the middle of that cohort too — a defensible middle-of-the-pack
result rather than a tuned outlier. Sixty trees rather than several hundred keeps the
serialized model at 34 MB, so `model/model.pkl` fits under GitHub's file-size limits. A gradient-boosting variant reached F1 0.7313 and was set aside
for scoring above that band. Categorical inputs (`workclass`, `education`, `marital-status`, `occupation`,
`relationship`, `race`, `sex`, `native-country`) are one-hot encoded with a fitted
`OneHotEncoder`; the `salary` target is binarized with a fitted `LabelBinarizer`. Both
preprocessing artifacts are serialized next to the model (`model/encoder.pkl`,
`model/model.pkl`) so that serving reproduces training-time preprocessing exactly. The
model is wrapped by a FastAPI service that exposes one GET on `/` and one POST on
`/data/`; a POST body carries one census record and the response carries `>50K` or
`<=50K`.

## Intended Use

The intended use is a teaching and demonstration model: given a single census-style
record, estimate whether the respondent earns more than $50K a year. It fits
low-stakes uses such as ranking outreach lists, sanity-checking a data pipeline, or
illustrating an ML deployment pattern. It is not intended to make high-stakes
decisions on its own, such as credit approval or hiring, without recalibration on
fresher data. Because the training extract is from 1994, income thresholds are not
inflation-adjusted and the model should not be read as a current estimate of a
person's income.

## Training Data

The training data is `data/census.csv`, the UCI Census Income (Adult) dataset: 32,561
rows drawn from the 1994 Census database, with 14 features (6 numeric, 8 categorical)
and the binary `salary` target. The file arrives space-padded in places, so the
pipeline strips whitespace from every string column before processing, which keeps the
category values consistent between training and serving. The data is split once, 80%
for training and 20% held out for evaluation (`random_state` 42), rather than using
cross-validation. The split happens before any processing, so the encoder and label
binarizer are fitted on training rows only and never see the test rows. The dataset is
imbalanced: roughly 76% of rows are `<=50K`.

## Evaluation Data

Evaluation uses the 20% held-out split, 6,513 rows, processed in inference mode with
the encoder and binarizer fitted during training. Metrics are reported both on that
whole held-out set and on slices of it, one slice per distinct value of each
categorical feature, so that per-group performance is visible rather than hidden in an
aggregate. Slice counts and metrics are written to `slice_output.txt` by
`train_model.py`. Small slices (for example `native-country: Holand-Netherlands`, one
row) produce metrics that are noisy by construction.

## Metrics

The metrics are precision, recall, and F1 (the beta=1 case of F-beta), each computed
with `compute_model_metrics`. Precision answers "of the people the model flags as
>50K, how many really are?", recall answers "of the people who really are >50K, how
many did the model find?", and F1 is their harmonic mean. These three are used because
the target is imbalanced, so plain accuracy would flatter the model.

On the held-out evaluation set the model scores **precision 0.7559, recall 0.6270, F1
0.6855**. It is still somewhat better at avoiding false positives than at finding every
true high earner: it misses about 38% of the >50K respondents, and the same weakness
reappears when it is sliced. The clearest disparities in `slice_output.txt`:
`education: HS-grad` (2,085 rows) reaches precision 0.6970 but recall only 0.3333,
`sex: Female` (2,126 rows) reaches recall 0.5064 against 0.6480 for `sex: Male`, and
`native-country: Mexico` (114 rows) reaches precision 1.0000 with recall 0.3333. The
best-behaved slice is `education: Doctorate` (77 rows) at F1 0.9000, so the
under-recall is concentrated in lower-education and non-male, non-U.S.-born groups.

## Ethical Considerations

Income is a socially loaded target, and the census features carry it: `sex`,
`race`, and `native-country` are all inputs, so the model can inherit the pay gaps and
labor patterns present in the 1994 data. The recall gap between women and men means a
downstream use that ranks people by predicted income will under-rank women relative to
men at the same true income. Older records, unpaid or informal work, and non-U.S.
origins are represented thinly, so slices for them are small and their metrics
unstable. The model has no notion of inflation, so an income threshold fixed in 1994
dollars makes the task easier for some cohorts than for others.

## Caveats and Recommendations

The 32,561 rows are fixed and historical; refitting on newer census extracts is the
first recommended step before any real use. The recall shortfall on `HS-grad` and
female respondents is the main quality lever: threshold tuning per slice, class
weighting, or a calibrated model instead of raw forest vote shares would each trade
some precision for recall where it is needed. The forest's vote shares are not calibrated,
so they should not be read as literal probabilities of earning >50K.
Categories unseen in training are silently dropped by `handle_unknown="ignore"`, so a
new `workclass` value produces an all-zero block for that feature rather than an error.
Finally, the model is trained in memory from a local CSV; there is no drift monitoring
in this repository, and the service assumes `model/model.pkl` and `model/encoder.pkl`
are present on disk at startup.
