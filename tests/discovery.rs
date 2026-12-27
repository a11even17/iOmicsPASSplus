use std::fs;
use std::path::Path;
use std::process::Command;

use iomicspass::{
    Config,
    discovery::{self, RunOptions},
};
use tempfile::tempdir;

const INPUT: &str = "tests/fixtures/discovery/input_param";

#[test]
fn all_tables_match_the_seeded_rcpp_run() {
    let dir = tempdir().unwrap();
    let expected = Path::new(INPUT).parent().unwrap().join("expected");
    let status = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .arg(INPUT)
        .arg(dir.path())
        .args(["--seed", "42"])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(
        fs::read_dir(dir.path()).unwrap().count(),
        fs::read_dir(&expected).unwrap().count()
    );
    for file in fs::read_dir(expected).unwrap() {
        let file = file.unwrap();
        let actual = dir.path().join(file.file_name());
        assert_eq!(
            fs::read_to_string(&actual).unwrap(),
            fs::read_to_string(file.path()).unwrap(),
            "{}",
            actual.display()
        );
    }
}

#[test]
fn high_threshold_ties_and_standalone_dump() {
    let dir = tempdir().unwrap();
    let mut cfg = Config::read(Path::new(INPUT)).unwrap();
    cfg.k = 12;
    cfg.use_prior = false;
    cfg.min_thres = Some(999.);
    cfg.cross_validate = false;
    let summary = discovery::run(
        &cfg,
        dir.path(),
        RunOptions {
            dump_imputed: true,
            seed: None,
        },
    )
    .unwrap();
    assert_eq!(
        (summary.samples, summary.selected, summary.errors),
        (15, 0, 15)
    );
    let text = fs::read_to_string(dir.path().join("SampleClass_Probabilities.txt")).unwrap();
    assert!(text.lines().skip(1).all(|s| s.ends_with("\tTie")));
    assert!(dir.path().join("imputedData_dataX.txt").is_file());
    assert!(!dir.path().join("CVerrors.txt").exists());
}

#[test]
fn failed_analysis_leaves_existing_tables_alone() {
    let dir = tempdir().unwrap();
    let bg = dir.path().join("BGlist.txt");
    fs::write(&bg, "previous\n").unwrap();
    let mut cfg = Config::read(Path::new(INPUT)).unwrap();
    cfg.pathway = Some(dir.path().join("missing.tsv"));
    assert!(discovery::run(&cfg, dir.path(), RunOptions::default()).is_err());
    assert_eq!(fs::read_to_string(bg).unwrap(), "previous\n");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
