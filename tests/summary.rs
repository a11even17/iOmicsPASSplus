use std::fs;
use std::path::Path;
use std::process::Command;

use iomicspass::summary::{Options, summarize};
use tempfile::tempdir;

const INPUT: &str = "tests/fixtures/discovery/expected";

#[test]
fn filtering_only_changes_the_saved_edge_views() {
    let work = tempdir().unwrap();
    let args = Options {
        min_thres: Some(1.1),
        threshold: Some(2.6),
        ..Default::default()
    };
    let stats = summarize(Path::new(INPUT), work.path(), &args).unwrap();
    assert_eq!(stats.selected, 13);
    assert_eq!(stats.samples, 14);
    assert_eq!(stats.accuracy, 100.);
    assert_eq!(stats.cv_error, Some(5.6));
    let output = |name| fs::read_to_string(work.path().join(name)).unwrap();
    assert_eq!(output("EdgesSelected.txt").lines().count(), 14);
    assert_eq!(output("TopNodes.txt").lines().nth(1), Some("C\tData X\t5"));
    assert_eq!(output("TopEdges.txt").lines().nth(1), Some("C\tID0\t2.406"));
    let matrix = output("ConfusionMatrix.txt");
    let opts = Options {
        threshold: Some(100.),
        ..args
    };
    let stats = summarize(Path::new(INPUT), work.path(), &opts).unwrap();
    assert_eq!(stats.selected, 0);
    assert_eq!(output("ConfusionMatrix.txt"), matrix);
    assert_eq!(output("TopEdges.txt"), "GeneA\tGeneB\tavg dik*\n");
}

#[test]
fn strict_cutoff_and_missing_predicted_class() {
    let input = tempdir().unwrap();
    let output = tempdir().unwrap();
    fs::write(input.path().join("EdgesSelected_minThres.txt"),
        "NodeA\tNodeB\tGeneA\tGeneB\tG_dikNew\tG_dir\tG_absdiknew\nA...datX\tB...datY\tA\tB\t1\tup\t1\nB...datY\tC...datX\tB\tC\t-1.1\tdown\t1.1\n").unwrap();
    fs::write(
        input.path().join("SampleClass_Probabilities.txt"),
        "TrueClass\tPredictedClass\nA\tB\nB\tB\nB\tB\n",
    )
    .unwrap();
    let opts = Options {
        threshold: Some(3.),
        ..Default::default()
    };
    assert!(summarize(input.path(), output.path(), &opts).is_err());
    let result = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .arg("summarize")
        .arg(input.path())
        .arg(output.path())
        .args(["--min-thres", "2", "--threshold", "3", "--group", "G"])
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(
        String::from_utf8(result.stdout)
            .unwrap()
            .contains("33.3% accuracy")
    );
    assert!(String::from_utf8(result.stderr).unwrap().contains("66.7%"));
    let edges = fs::read_to_string(output.path().join("TopEdges.txt")).unwrap();
    assert_eq!(edges, "GeneA\tGeneB\tG dik*\tDirection\nB\tC\t1.1\tdown\n");
}

#[test]
fn first_minimum_and_nearest_cv_row_when_distances_tie() {
    let input = tempdir().unwrap();
    let output = tempdir().unwrap();
    for name in [
        "EdgesSelected_minThres.txt",
        "SampleClass_Probabilities.txt",
    ] {
        fs::copy(Path::new(INPUT).join(name), input.path().join(name)).unwrap();
    }
    fs::write(input.path().join("CVerrors.txt"),
        "Threshold\tCVerror\tMeanCV_NumEdgesSelected\tNumEdgesSelected\n0\t0.4\t21\t21\n1\t0.1\t20\t20\n2\t0.1\t12\t12\n").unwrap();
    let opts = Options {
        threshold: Some(0.5),
        ..Default::default()
    };
    let stats = summarize(input.path(), output.path(), &opts).unwrap();
    assert_eq!(stats.min_thres, Some(1.));
    assert_eq!(stats.cv_error, Some(40.));
}
