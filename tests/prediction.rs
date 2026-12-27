use iomicspass::{
    predict::{PredictOptions, predict},
    prior::create_prior,
};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn compare_priors(actual: &str, expected: &str) {
    // the fixtures come from arm64 r, intel's exp can differ in the last digit of the fit
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert_eq!(actual, expected);
        return;
    }
    assert_eq!(actual.lines().count(), expected.lines().count());
    for (i, (a, b)) in actual.lines().zip(expected.lines()).enumerate() {
        let a: Vec<_> = a.split('\t').collect();
        let b: Vec<_> = b.split('\t').collect();
        assert_eq!(a.len(), b.len());
        for (j, (x, y)) in a.iter().zip(&b).enumerate() {
            if i == 0 || j == 0 || *y == "NA" {
                assert_eq!(x, y);
            } else {
                let delta = (x.parse::<f64>().unwrap() - y.parse::<f64>().unwrap()).abs();
                assert!(delta <= 1e-14, "row {i}, column {j}, expected {y}, got {x}");
            }
        }
    }
}

#[test]
fn clinical_priors_match_glm_and_multinom() {
    let dir = tempdir().unwrap();
    let inputs = Path::new("tests/fixtures/clinical");
    for model in ["binary", "multi"] {
        let prior = create_prior(
            &inputs.join(format!("{model}.tsv")),
            "outcome",
            &["cat".into()],
            Some(&inputs.join("test.tsv")),
        )
        .unwrap();
        assert!(prior.converged);
        assert!(prior.probabilities[3].iter().all(|p| p.is_nan()));
        let output = dir.path().join("prior.tsv");
        prior.write(&output).unwrap();
        let expected = fs::read_to_string(inputs.join(format!("{model}-test.txt"))).unwrap();
        compare_priors(&fs::read_to_string(&output).unwrap(), &expected);
    }
}

#[test]
fn predict_from_exported_parameters() {
    let dir = tempdir().unwrap();
    let test = dir.path().join("samples.tsv");
    let raw = include_str!("fixtures/discovery/x.tsv");
    let samples: Vec<_> = raw
        .lines()
        .map(|line| line.split('\t').take(7).collect::<Vec<_>>().join("\t"))
        .collect();
    fs::write(&test, samples.join("\n")).unwrap();
    let result = predict(
        Path::new("tests/fixtures/discovery/expected/PredictiveEdges_Parameters.txt"),
        &test,
        &PredictOptions::default(),
    )
    .unwrap();
    let output = dir.path().join("predictions.tsv");
    result.write(&output).unwrap();
    assert_eq!(
        fs::read_to_string(output).unwrap(),
        include_str!("fixtures/clinical/predicted.tsv")
    );
}

#[test]
fn partial_signatures_check_coverage_and_keep_ties() {
    let dir = tempdir().unwrap();
    let params = dir.path().join("model");
    let data = dir.path().join("test");
    fs::write(&params, "GeneA\tGeneB\tInteractionType\tSign\tSi\tSo\tA_Xikbar\tB_Xikbar\nx\ty\tWITHIN\t-1\t1\t1\t-1\t1\nx\tz\tWITHIN\t1\t1\t1\t0\t1\n").unwrap();
    fs::write(&data, "id\ts1\ts2\nx\t1\t3\ny\t1\t0\n").unwrap();
    let mut options = PredictOptions {
        standardize: false,
        ..Default::default()
    };
    assert!(predict(&params, &data, &options).is_err());
    options.prop = 0.6;
    let result = predict(&params, &data, &options).unwrap();
    assert_eq!((result.matched, result.required), (2, 3));
    assert_eq!(result.rows[0].assigned.as_deref(), Some("tied"));
    assert_eq!(result.rows[1].assigned.as_deref(), Some("B"));
}

#[test]
fn only_partial_signatures_resolve_duplicate_features_by_first_match() {
    let dir = tempdir().unwrap();
    let params = dir.path().join("model");
    let data = dir.path().join("test");
    fs::write(&params, "GeneA\tGeneB\tInteractionType\tSign\tSi\tSo\tA_Xikbar\tB_Xikbar\nA\tB\tWITHIN\t1\t1\t1\t1\t2\nC\tA\tWITHIN\t1\t1\t1\t1\t2\n").unwrap();
    let opts = PredictOptions {
        standardize: false,
        prop: 0.6,
        ..Default::default()
    };
    let input = "id\ts1\ts2\nA\t1\t2\nB\t2\t5\nA\t6\t4\n";
    fs::write(&data, input).unwrap();
    let result = predict(&params, &data, &opts).unwrap();
    assert_eq!(result.rows[0].scores[0], 1. - 2. * 0.5_f64.ln());
    fs::write(&data, format!("{input}C\t3\t2\n")).unwrap();
    let err = predict(&params, &data, &opts).err().unwrap();
    assert!(
        err.to_string()
            .contains("multiple rows for predictive feature A")
    );
}

#[test]
fn clinical_levels_follow_r_collation_and_numeric_factor_codes() {
    let dir = tempdir().unwrap();
    let train = dir.path().join("clinical.tsv");
    let rows = include_str!("fixtures/clinical/multi.tsv")
        .replace("old", "Old")
        .replace("young", "Young");
    fs::write(&train, rows).unwrap();
    let test = dir.path().join("clinical-test.tsv");
    let rows = include_str!("fixtures/clinical/test.tsv").replacen("\t2\n", "\t2.0\n", 1);
    fs::write(&test, rows).unwrap();
    let prior = create_prior(&train, "outcome", &["cat".into()], Some(&test)).unwrap();
    assert_eq!(prior.groups, ["mid", "Old", "Young"]);
    let output = dir.path().join("priors.tsv");
    prior.write(&output).unwrap();
    let expected = include_str!("fixtures/clinical/multi-test.txt")
        .replace("old", "Old")
        .replace("young", "Young");
    compare_priors(&fs::read_to_string(&output).unwrap(), &expected);
}

#[test]
fn streaming_keeps_the_original_rows_for_sample_scaling() {
    let dir = tempdir().unwrap();
    let params = dir.path().join("model");
    let data = dir.path().join("test");
    let model = "GeneA\tGeneB\tInteractionType\tSign\tSi\tSo\tA_Xikbar\tB_Xikbar\r\nx\ty\tWITHIN\t1\t0.5\t0.5\t-4\t1\r\n";
    fs::write(&params, model).unwrap();
    let mut input = String::from(
        "id\ta\tb\tc\nu\t1\t2\t4\nv\t1\t4\t16\nw\t1\t16\t256\nx\t1\t8\t64\ny\t1\t2\t4\n",
    );
    let opts = PredictOptions {
        log2: true,
        ..Default::default()
    };
    for filtered in [false, true] {
        assert_eq!(input.len() > model.len(), filtered);
        fs::write(&data, &input).unwrap();
        let result = predict(&params, &data, &opts).unwrap();
        assert_eq!((result.matched, result.required), (2, 2));
        // after taking logs the first three rows have sds 1, 2 and 4, so the edge is -4, 0 and 1
        let penalty = -2. * 0.5_f64.ln();
        assert_eq!(result.rows[0].scores, [penalty, 25. + penalty]);
        assert_eq!(result.rows[1].scores, [16. + penalty, 1. + penalty]);
        assert_eq!(result.rows[2].scores, [25. + penalty, penalty]);
        input.push_str("unused1\t1\t1\t1\nunused2\t2\t2\t2\nunused3\t3\t3\t3\n");
    }
    fs::write(&data, format!("{input}ignored\tbad\t1\t2\n")).unwrap();
    let error = predict(&params, &data, &opts).err().unwrap();
    assert!(error.to_string().contains("reading ignored"));
}

#[test]
fn a_single_multinomial_prediction_drops_the_class_columns_only_on_disk() {
    let dir = tempdir().unwrap();
    let test = dir.path().join("single.tsv");
    fs::write(&test, "ID\tb\ta\tcat\nt1\t0.003\t1.1093\t2\n").unwrap();
    let prior = create_prior(
        Path::new("tests/fixtures/clinical/multi.tsv"),
        "outcome",
        &["cat".into()],
        Some(&test),
    )
    .unwrap();
    assert!(prior.drops_dimensions());
    assert_eq!(prior.groups, ["mid", "old", "young"]);
    assert_eq!(prior.probabilities[0].len(), 3);
    let output = dir.path().join("prior.tsv");
    prior.write(&output).unwrap();
    compare_priors(
        &fs::read_to_string(output).unwrap(),
        "ID\ty.pred\nt1\t0.215597217816401\nt1\t0.0487579468934029\nt1\t0.735644835290196\n",
    );
}

#[test]
fn a_missing_outcome_selects_the_two_level_multinom_fit() {
    let dir = tempdir().unwrap();
    let train = dir.path().join("train.tsv");
    let input = include_str!("fixtures/clinical/binary.tsv").replace("s7\tA\t", "s7\tNA\t");
    fs::write(&train, input).unwrap();
    let prior = create_prior(&train, "outcome", &["cat".into()], None).unwrap();
    assert!(prior.multinomial);
    assert_eq!(prior.groups, ["A", "B"]);
    let output = dir.path().join("prior.tsv");
    prior.write(&output).unwrap();
    let table = fs::read_to_string(output).unwrap();
    let first = table.lines().take(4).collect::<Vec<_>>().join("\n");
    compare_priors(
        &first,
        "ID\ty.pred\ns1\t0.538755831616133\ns2\t0.234906801076808\ns3\t0.555782065785353",
    );
}
