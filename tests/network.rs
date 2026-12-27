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
            fused_edges: Some(4)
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
