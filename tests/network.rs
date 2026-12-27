use std::fs;
use std::path::Path;

use iomicspass::network::{Criterion, Layer, NetworkOptions, ResultKind, infer};
use tempfile::tempdir;

const FIXTURE: &str = "tests/fixtures/network";

fn layers() -> [Layer; 2] {
    [("X", "Protein"), ("Y", "miRNA")].map(|(id, name)| Layer {
        name: name.into(),
        path: Path::new(FIXTURE).join(format!("{id}.tsv")),
    })
}

fn compare(output: &Path, name: &str) {
    let expected = Path::new(FIXTURE).join("expected").join(name);
    assert_eq!(
        fs::read_to_string(output.join(name)).unwrap(),
        fs::read_to_string(expected).unwrap(),
        "{name}"
    );
}

#[test]
fn fixed_lambda_and_hybrid_match_reference() {
    let dir = tempdir().unwrap();
    let opts = NetworkOptions {
        lambda: Some(0.2),
        prior: Some(Path::new(FIXTURE).join("prior.tsv")),
        ..Default::default()
    };
    let summary = infer(&layers(), dir.path(), &opts).unwrap();
    assert!(matches!(
        summary.result,
        ResultKind::Network {
            edges: 11,
            fused_edges: Some(4),
            overlap: Some(3)
        }
    ));
    assert!(!summary.hit_limit);
    assert!(summary.outliers.is_empty());
    for name in [
        "Combined_data.txt",
        "Estimated_Network_glasso.txt",
        "glasso_estimated_icov.txt",
        "PartialCorrelation_icov.txt",
        "Fusednetwork_hybridmethod.txt",
    ] {
        compare(dir.path(), name);
    }
}

#[test]
fn calibration_matches_huge_and_stops_before_final_fit() {
    let dir = tempdir().unwrap();
    let opts = NetworkOptions {
        num_lambda: 6,
        folds: 3,
        criterion: Criterion::Cv,
        ..Default::default()
    };
    let result = infer(&layers(), dir.path(), &opts).unwrap().result;
    let ResultKind::Calibration {
        criterion,
        lambda,
        scores,
    } = result
    else {
        panic!("expected calibration")
    };
    assert_eq!(criterion, Criterion::Cv);
    assert_eq!(lambda, scores[2].lambda);
    compare(dir.path(), "CalibrationScores_glasso.csv");
    assert!(!dir.path().join("glasso_estimated_icov.txt").exists());
}

#[test]
fn empty_network_still_writes_a_header() {
    let dir = tempdir().unwrap();
    let opts = NetworkOptions {
        lambda: Some(10.),
        ..Default::default()
    };
    let result = infer(&layers(), dir.path(), &opts).unwrap();
    assert!(matches!(
        result.result,
        ResultKind::Network { edges: 0, .. }
    ));
    let network = fs::read_to_string(dir.path().join("Estimated_Network_glasso.txt")).unwrap();
    assert_eq!(network.lines().count(), 1);
}

#[test]
fn invalid_grid_preserves_previous_outputs() {
    let dir = tempdir().unwrap();
    let opts = NetworkOptions {
        lambdas: vec![0.5, 0.75],
        ..Default::default()
    };
    let scores = dir.path().join("CalibrationScores_glasso.csv");
    fs::write(&scores, "previous").unwrap();
    assert!(infer(&layers(), dir.path(), &opts).is_err());
    assert_eq!(fs::read_to_string(scores).unwrap(), "previous");
}

#[test]
fn network_accuracy_and_likelihood_follow_the_r_helpers() {
    use iomicspass::network::{assess_accuracy, log_likelihood};
    use nalgebra::DMatrix;
    let mut truth = DMatrix::zeros(4, 4);
    let mut predicted = DMatrix::zeros(4, 4);
    for i in 1..4 {
        truth[(0, i)] = 1.;
        predicted[(0, i)] = 1.;
    }
    predicted[(0, 3)] = 0.;
    predicted[(1, 2)] = 1.;
    let rates = assess_accuracy(&truth, &predicted).unwrap();
    assert_eq!(rates.sensitivity, 2. / 3.);
    assert_eq!(rates.specificity, 2. / 3.);
    assert_eq!(rates.precision, 2. / 3.);
    assert_eq!(rates.fallout, 1. / 3.);
    assert_eq!(rates.mcc, 1. / 3.);
    assert!(assess_accuracy(&predicted, &DMatrix::zeros(2, 2)).is_err());
    let test = DMatrix::from_row_slice(3, 2, &[1., 4., 2., 2., 3., 0.]);
    let precision = DMatrix::from_row_slice(2, 2, &[3., 1., 1., 2.]);
    assert_eq!(
        log_likelihood(&precision, &test, false).unwrap(),
        -16.171686262697698
    );
    assert_eq!(
        log_likelihood(&precision, &test, true).unwrap(),
        -4.1716862626976985
    );
    assert_eq!(
        log_likelihood(&DMatrix::zeros(2, 2), &test, false).unwrap(),
        f64::NEG_INFINITY
    );
}
