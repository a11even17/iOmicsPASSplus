use iomicspass::{
    predict::{PredictOptions, predict},
    prior::create_prior,
};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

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
        assert_eq!(fs::read_to_string(&output).unwrap(), expected);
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
