# Running iOmicsPASS+ in Rust

Build with `cargo build --release --locked` on the `rust` branch. The executable is `target/release/iomicspass` (`iomicspass.exe` on Windows). The default build needs no R installation, C++ compiler or external linear algebra library. You can copy just the executable to another compatible machine. The Rust library exposes the same analysis routines through [src/lib.rs](src/lib.rs).

## From measurements to predictions

Run this example from the repository root in a POSIX shell. It uses seven features from the bundled Tulip example. The group, batch and numeric covariate in [example.tsv](tests/fixtures/network/example.tsv) are synthetic. Scoring the same 17 samples checks that the saved model can be reused. It does not estimate performance on new data.

```sh
bin=target/release/iomicspass
work=$(mktemp -d)
data=tests/fixtures/network

"$bin" network "$work/calibration" --x "$data/X.tsv" --y "$data/Y.tsv" \
  --names Protein,miRNA --criterion CV --num-lambda 6 --folds 3 --no-plots

"$bin" network "$work/net" --x "$data/X.tsv" --y "$data/Y.tsv" \
  --names Protein,miRNA --lambda 0.3440879477580908 \
  --prior-network "$data/prior.tsv" --no-plots

"$bin" prior "$data/example.tsv" "$work/priors.tsv" --categorical batch

"$bin" params "$work/input_param" --x "$work/net/Combined_data.txt" \
  --within "$work/net/Estimated_Network_glasso.txt" \
  --phenotype "$data/example.tsv" --prior "$work/priors.tsv" \
  --standardize false --folds 3 --min-thres 0

"$bin" run "$work/input_param" "$work/results" --seed 42 --plot-cv
"$bin" plot-cv "$work/results" "$work/cv.pdf"

"$bin" predict "$work/results/PredictiveEdges_Parameters.txt" \
  "$work/net/Combined_data.txt" "$work/predictions.tsv" \
  --prior "$work/priors.tsv" --no-standardize
```

The first call prints the selected penalty. The second uses that value to fit seven graphical lasso edges and four hybrid edges, two of which overlap. Use the penalty printed for your own data. The combined matrix has already been logged and standardized, so the later commands skip both transformations. The explicit threshold of zero keeps all seven edges for this example. Omit `--min-thres` to let cross-validation choose it.

`$work/predictions.tsv` contains one row per sample with discriminant scores, probabilities and the assigned class. For a held-out set, use a separate measurement table and create matching priors with `prior --test`.

## Files and commands

Use input tables with a header and UTF-8 names. The reader tries tabs first, then commas for single-column headers, matching the app’s upload order. Output tables keep their original delimiters. Use `NA` or an empty numeric field for a missing measurement. Keep sample IDs consistent across files. As in R, a column of integer IDs loses leading zeros, while mixed text IDs and measurement headers keep their spelling. Use a prefix such as `S001` when padding matters. The legacy discovery reader keeps identifiers literal. A path inside a parameter file is resolved from the working directory of `run`. Absolute paths are useful when you move the parameter file. Use a fresh output directory for each analysis. Files unrelated to the current run are left in place.

| R entry point | Rust command | Result |
| --- | --- | --- |
| `INSTALL.iOmicsPASS` | `init [DIR]` | Create the analysis directories, Cargo handles compilation |
| [Tulip example](scripts/export-tulip.R) | `export-tulip DIR` | Unpack the bundled inputs and write the three example parameter files |
| `createInputParam` | `params FILE` | A parameter file for discovery |
| `iOmicsPASS.R`, `iOmicsPASS_core` | `run FILE [OUT]` | Discovery, optional CV and enrichment tables |
| Saved results in the app | `summarize INPUT OUT` | Filtered edges, top nodes, top edges and confusion counts |
| Gene and network enrichment in the app | `enrich MODE INPUT OUTPUT` | Direction-specific pathway tests, corrections and cutoffs |
| `Plot_CrossValidation` | `plot-cv INPUT [FILE]` | Cross-validation plot from a directory or `CVerrors.txt` |
| `createPrior` | `prior TRAIN OUTPUT` | Fitted class probabilities for training or test samples |
| `Predict.iOmicsPASS` | `predict PARAMETERS DATA OUTPUT` | Per-sample predictions from the saved edge table |
| `NetDeconvolute` | `network [OUT]` | Calibration scores or a fitted network, with optional hybrid fusion |

Use `iomicspass COMMAND --help` for flags. Set `RAYON_NUM_THREADS` to limit parallel work, especially when fitting several large covariance matrices at once.

### Discovery

- Supply `--x` with one feature per row, the name in the first column and sample IDs in the header. The first two columns of `--phenotype` give sample ID and class. Additional columns are ignored for discovery.
- `--within` takes two X features and a direction of `1` or `-1` per row. For cross-layer edges supply `--y` and `--between`, with X first and Y second. Only edges consistent with the observed direction survive. For a third matrix supply `--z` and `--normalize-by X` or `--normalize-by Y`.
- `--log` and `--standardize` each accept one boolean or comma-separated flags in X,Y,Z order. Discovery uses base-2 logs. Filtering uses `--min-obs` and `--min-prop` within each group. `--impute`, `--k` and `--block-size` control the legacy KNN path.
- `--pathway` enables enrichment. Its columns are feature, pathway ID and annotation. Set `--bg-prop`, `--min-bg-size` and `--min-sig-size` to filter pathways. `--prior` takes an ID column followed by one probability column per class.
- `params` follows the parameter generator's defaults, including five folds. `run` uses the Rcpp wrapper's defaults for omitted keys in existing files. The older `iomicspass FILE OUT` invocation also works. Use `run --legacy` to match the old standalone binary. It defaults to log transforms, takes the last repeated parameter, recognizes `Z_TRANSFORM_X` instead of `ZTRANS_X` (likewise Y and Z), intersects X and Z before reading within-layer edges, and writes imputed data when available. `params --legacy` writes the corresponding keys and plain integer counts. The default output directory is `iOmicsPASS/Output`.
- Discovery evaluates 30 thresholds and uses the first minimum unless `MIN_THRES` is set. `--no-cv` on `params` requires `--min-thres`. With CV enabled, `run` prints its shuffle seed. Supply `--seed` to reproduce it. `--dump-imputed` requests the legacy imputation tables. `--plot-cv` writes the compact report. Use `plot-cv` for the longer labels or `plot-cv --compact` to regenerate the compact version. Give `plot-cv` a `.png` or `.jpg` path for the 200 dpi image report. On image reports, `--min-thres` marks a fitted value and `--threshold` marks a second selected value.
- The main tables are `EdgesSelected_minThres.txt`, `AttributesTable.txt`, `SampleClass_Probabilities.txt` and `PredictiveEdges_Parameters.txt`. Enrichment writes up and down tables per class. See the [seeded output fixture](tests/fixtures/discovery/expected) for the complete set.

### Inspect a saved run

`summarize RESULTS OUT` reads the selected edges, sample probabilities and optional CV table. It writes `EdgesSelected.txt`, `TopNodes.txt`, `TopEdges.txt` and `ConfusionMatrix.txt`. Set `--group NAME` to rank edges by one class. Otherwise the top ten are ranked by mean absolute score. The app looks for lowercase `_diknew` for display and falls back to the magnitude when the saved column is `_dikNew`.

Use `--threshold VALUE` to filter the existing edges by the app's strict cutoff. Supply `--params FILE` for a fixed fit or `--min-thres VALUE` for the exact threshold printed by `run`. Otherwise the first minimum in the saved CV table provides the fitted threshold, with the precision of that table. This operation cannot recover discarded edges. It leaves sample predictions unchanged and reports the error at the nearest saved CV threshold. The CLI warns if the app's diagonal accuracy differs from the percentage matching by class name.

### Additional enrichment tests

The app has two additional tests that use different backgrounds from discovery. With a results directory and the original parameters, run either test without starting the app.

```sh
bin=target/release/iomicspass
data=tests/fixtures/discovery
work=$(mktemp -d)
"$bin" enrich gene "$data/expected" "$work/genes.tsv" --group amber --params "$data/input_param" --min-genes 2
"$bin" enrich network "$data/expected" "$work/edges.tsv" --group amber --params "$data/input_param"
"$bin" enrich discovery "$data/expected" "$work/adjusted.tsv" --group amber --correction bonferroni
```

- `gene` counts distinct genes in the selected layer (`--layer X`, `Y` or `both`). Set `--min-genes` to change the minimum background count from five. `--class KEGG` restricts the pathway IDs tested. `--background` accepts `data` (default), `pathway`, `hgnc_all` or `hgnc_protein_product`. Alternatively, use `--custom-background FILE` with one gene per line or a tab-separated table with a header and genes in column one.
- `network` uses all distinct unordered pairs from the supplied networks and tests pathways containing at least three of those pairs. The original `NumGene_inPathway` heading holds an edge count in this mode.
- Both modes accept `EdgesSelected_minThres.txt` directly. Supply `--pathway`, `--x`, `--y`, `--within` and `--between` as needed to supply or override paths from `--params`. The `discovery` mode reads the saved enrichment files from a directory and retains their original additional columns.
- Choose `--direction up`, `down` or `both` (default). Each direction is corrected separately using `--correction BH` (default), `bonferroni`, `qvalue` or `none`. The Rust implementation includes the q-value smoother and uses BH if the estimate fails. To match an R installation without the optional qvalue package, select BH.
- The defaults are `--p-value 0.05 --fdr 0.25`. Set both to 1 for all tested pathways. If no result passes, the app returns up to 15 leading results and the CLI prints a warning. An empty test set produces a single newline. Add `--plot PATH.png` or `--plot PATH.jpg` to draw the first 25 results using the selected correction.

### Clinical priors and prediction

`prior` reads an ID column, an outcome named `Group` by default and the remaining covariates. Change the outcome with `--outcome`. Text predictors are categorical. Use `--categorical batch,site` for explicit factors, including numeric codes. The fit uses complete rows. R counts missing outcomes when choosing between binomial logistic regression and a multinomial fit, then omits the incomplete rows and drops empty groups. `--test` accepts IDs and the same predictors with their training levels.

For a multinomial fit with only two groups remaining or a single held-out sample, R writes one `y.pred` column. The CLI reproduces that file and warns that it lacks named class columns for prediction. The library retains the full matrix in `Prior.probabilities`.

`predict` reads `PredictiveEdges_Parameters.txt` and a feature-by-sample table. `--log2` transforms raw values before the default standardization. Use `--no-standardize` on preprocessed data. `--prop` sets the minimum fraction of required features, by default 0.8. Only complete edges are scored. With `--prior`, supply probabilities for the samples being scored. Otherwise each class has the same prior. When the saved signature is smaller than the assay, prediction reads the signature first and keeps only the measurement rows needed to score it.

### Network inference

- Supply `--x` and optionally `--y` and `--z` with at least ten shared samples. `--names` sets the data type labels. Network inference takes natural logs of positive values and standardizes by feature unless `--no-log` or `--no-standardize` is set. `--correlation` fits from correlations. Each feature must have at least half of its measurements observed.
- For multiple layers PCA uses complete features and is skipped if fewer than 70% are complete or fewer than two remain. Use `--no-outliers` to keep flagged samples or `--skip-pca` to skip this step entirely.
- Without `--lambda`, calibration writes `CalibrationScores_glasso.csv` and stops. Choose `--criterion AIC`, `BIC`, `eBIC` (default) or `CV`. Set `--num-lambda` and `--folds`, or give a descending grid such as `--lambdas 0.6,0.4,0.25,0.15,0.1`. The R fallback order applies when a criterion selects the first penalty.
- With a fixed `--lambda`, the output includes `Combined_data.txt`, `Estimated_Network_glasso.txt`, `glasso_estimated_icov.txt` and `PartialCorrelation_icov.txt`. For hybrid fusion, `--prior-network` takes two feature names, a sign and two layer codes (`X`, `Y` or `Z`). `--cutoff` defaults to 0.5. The additional edge list is `Fusednetwork_hybridmethod.txt`.
- The default network output directory is `Output`. `--input-dir DIR` also copies the combined matrix and edge lists to a discovery input directory. `--tag` adds a suffix to plot names. `--no-plots` skips rendering. Above 2,000 features disable the heatmaps with `--no-covariance-plot` or `--no-plots`.

## Run the full Tulip example

The executable includes the six compressed data frames in [data](data). The exporter writes eight input tables under `iOmicsPASS/inputFiles` and prints the paths to three parameter files. It leaves existing files in place and reports any naming conflict. Use a fresh directory because each parameter file points to its inputs by absolute path.

```sh
bin=target/release/iomicspass
work=$(mktemp -d)
"$bin" export-tulip "$work"
for tag in x xy cv
do
  "$bin" run "$work/iOmicsPASS/input_param_$tag" "$work/results-$tag" --seed 42
done
```

The protein-only fit selects 44 of 51 edges at threshold 2.4. Adding the microRNA layer gives 329 of 349 at threshold 1.8. With seed 42, cross-validation selects threshold zero and keeps all 349 edges.

## Reproducing the reference results

The primary reference is the R package's current Rcpp path. The CLI writes the original table names, column order and numeric formats. PDF, PNG and JPEG reports are drawn in Rust and differ in rendering and file bytes. The implementations and licenses are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

The default build targets the table output of R 4.6.1 with its bundled BLAS and LAPACK on Apple silicon. The [Rust routines](src/network/linear/native) preserve the reduction order, rounding and tie handling used for symmetric eigenvalues, singular vectors, Cholesky factors and determinants. This matters when there are more features than samples. A small change in the sign of the lowest eigenvalue can trigger a different covariance correction. The input reader also follows R's conversion of long decimals. The [math routines](src/math/mod.rs) keep the same rounding on Intel and Apple silicon, including the logarithms and exponentials in clinical fits and the powers in enrichment probabilities. On Windows the MSVC build uses the Rust libm crate for fused multiply-add, so processors without that instruction also round just once.

For reproducible comparisons, use the same input bytes, settings and shuffle seed. Other R builds, math libraries, locales and standard library shuffle implementations can change the final digits or ordering.

Several details matter for reproducing the original behavior.

- The seed uses MT19937 with the libc++ shuffle order. The original C++ chooses a random seed and its shuffle depends on the platform. Discovery CV and the final classifier use different default priors.
- The Rcpp standard deviation includes the missing sentinel even when the mean skips it. The legacy KNN counter stays at zero, so only a feature named `ID0` receives the estimates. Z normalization retains the original tag lookups and feature intersection order.
- Prediction centers each feature and indexes the standard deviations by sample, as in `Predict.iOmicsPASS`. With more samples than feature rows, later samples can tie. Binary prior columns follow the first-seen group order even when the fit uses sorted factor levels.
- For undefined reads in the original, the Rust distance calculation starts at zero across leading gaps and the direction filter uses zero for an absent Y column. That sample stays out of the fit. A guaranteed hypergeometric hit has probability one even at the lower boundary where Boost can reject the CDF argument.
- Empty networks retain their headers. Hybrid fusion keeps the prior matrix square and counts unique unordered overlapping pairs. The R comparison bypasses two failing helper calls for this case while retaining the R scoring and cutoff calculations.

### Checks

`cargo test --locked` runs without R. It checks the examples above, the exact calibration CSV for a singular covariance, and individual values and vectors from the numerical routines.

The direct comparison scripts require Python 3, R, its C++ build tools and the R packages `Rcpp`, `BH`, `nnet`, `huge` (tested with 2.0.1), `corpcor`, `pracma` and `RColorBrewer`. The additional enrichment checks run the server calculations directly without loading Shiny and include the optional qvalue comparisons when that R package is installed. The discovery check pins the shuffle seed in a temporary copy of the original C++ source. Its seeded comparisons target libc++. The `--legacy` check also compiles the older executable in a temporary directory. It disables enrichment in the small KNN and Z cases where the older executable aborts on an empty vector. The Rcpp checks include enrichment on those same inputs. The model check with `--stress` adds 200 clinical fits and 200 predictions, covering missing values, repeated predictors, partial signatures and held-out samples. The network stress test adds 96 one-, two- and three-layer fits, including all four selection criteria and matrices with more features than samples. Each generated model and network case runs twice, once with the usual 15 significant digits from R and once with 17 to exercise full-precision input. The scripts compare table bytes and report the first changed cell in each file.

```sh
cargo build --release --locked
Rscript scripts/check-discovery.R target/release/iomicspass 1 --stress --legacy
Rscript scripts/check-models.R target/release/iomicspass --stress
Rscript scripts/check-enrichment.R target/release/iomicspass --large
Rscript scripts/check-summary.R target/release/iomicspass
Rscript scripts/check-network.R target/release/iomicspass --large --stress
```

For development, the optional `reference-lapack` feature compares the Rust routines directly with an installed LAPACK. The command below compares every entry on the reference platform. It uses a separate build directory to keep the standalone executable intact. Only this build looks for `libRlapack` under `R_HOME` or `R RHOME`, falling back to the system LAPACK. The selected library must remain available while running that build.

```sh
cargo test --locked --release --features reference-lapack --target-dir target/reference \
  --lib standalone_matches_reference_lapack -- --ignored
```
