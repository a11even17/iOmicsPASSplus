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
    let status = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .arg(INPUT)
        .arg(dir.path())
        .args(["--seed", "42"])
        .status()
        .unwrap();
    assert!(status.success());
    check_tables(dir.path());
}

#[test]
fn csv_uploads_match_the_tab_separated_inputs() {
    let dir = tempdir().unwrap();
    let mut config = Config::read(Path::new(INPUT)).unwrap();
    for file in [
        &mut config.x,
        &mut config.phenotype,
        config.within.as_mut().unwrap(),
        config.pathway.as_mut().unwrap(),
        config.prior.as_mut().unwrap(),
    ] {
        let csv = dir.path().join(file.file_stem().unwrap());
        let mut source = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .has_headers(false)
            .from_path(&*file)
            .unwrap();
        let mut writer = csv::WriterBuilder::new()
            .quote_style(csv::QuoteStyle::Always)
            .from_path(&csv)
            .unwrap();
        for row in source.records() {
            writer.write_record(&row.unwrap()).unwrap();
        }
        writer.flush().unwrap();
        *file = csv;
    }
    let output = dir.path().join("results");
    discovery::run(
        &config,
        &output,
        RunOptions {
            seed: Some(42),
            dump_imputed: false,
        },
    )
    .unwrap();
    check_tables(&output);
}

fn check_tables(dir: &Path) {
    let expected = Path::new(INPUT).parent().unwrap().join("expected");
    assert_eq!(
        fs::read_dir(dir).unwrap().count(),
        fs::read_dir(&expected).unwrap().count()
    );
    for file in fs::read_dir(expected).unwrap() {
        let file = file.unwrap();
        let actual = dir.join(file.file_name());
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

#[test]
fn a_partial_z_intersection_preserves_the_original_background() {
    let work = tempdir().unwrap();
    let mut cfg = Config::read(Path::new(INPUT)).unwrap();
    let z = work.path().join("z.tsv");
    let x = fs::read_to_string(&cfg.x).unwrap();
    fs::write(&z, x.replace("\nG\t", "\nB\t")).unwrap();
    cfg.z = Some(z);
    cfg.analyze_z = true;
    cfg.log[2] = true;
    cfg.normalize_by = 'X';
    cfg.impute = false;
    cfg.cross_validate = false;
    let out = work.path().join("results");
    let summary = discovery::run(&cfg, &out, RunOptions::default()).unwrap();
    assert_eq!((summary.edges, summary.selected), (21, 16));
    let transformed = fs::read_to_string(out.join("Ztransform_dataX.txt")).unwrap();
    let names: Vec<_> = transformed
        .lines()
        .skip(1)
        .map(|s| s.split_once("...").unwrap().0)
        .collect();
    assert_eq!(names, ["B", "C", "D", "E", "F", "ID0"]);
    let parameters = fs::read_to_string(out.join("PredictiveEdges_Parameters.txt")).unwrap();
    assert!(
        parameters.lines().any(
            |line| line == "B\tG\tWITHIN\t-1\t0.990907\t0.977399\t-2.64567\t-2.86591\t-2.64567"
        )
    );
}

#[test]
fn missing_y_column_affects_direction_but_stays_out_of_the_fit() {
    let work = tempdir().unwrap();
    let input = |name: &str, contents: &str| {
        let path = work.path().join(name);
        fs::write(&path, contents).unwrap();
        path
    };
    let cfg = Config {
        x: input("x", "id\ta\tb\tc\td\te\tf\nX1\t20\t1\t2\t3\t4\t5\n"),
        y: Some(input("y", "id\tb\tc\td\te\tf\nY1\t1\t2\t3\t4\t6\n")),
        phenotype: input(
            "phenotype",
            "id\tgroup\na\tA\nb\tA\nc\tA\nd\tB\ne\tB\nf\tB\n",
        ),
        between: Some(input("edges", "a\tb\tsign\nX1\tY1\t-1\nX1\tY1\t1\n")),
        standardize: [false; 3],
        analyze_y: true,
        cross_validate: false,
        min_thres: Some(0.),
        ..Config::default()
    };
    let out = work.path().join("out");
    let summary = discovery::run(&cfg, &out, RunOptions::default()).unwrap();
    assert_eq!(summary.samples, 5);
    let data = fs::read_to_string(out.join("Expressiondata_edges.txt")).unwrap();
    assert_eq!(
        data,
        "Edge\tb\tc\td\te\tf\nX1...datX___Y1...datY\t0\t0\t0\t0\t-1\n"
    );

    // a missing reading in an existing column is skipped by the direction check
    input("y", "id\ta\tb\tc\td\te\tf\nY1\tNA\t1\t2\t3\t4\t6\n");
    discovery::run(&cfg, &out, RunOptions::default()).unwrap();
    let data = fs::read_to_string(out.join("Expressiondata_edges.txt")).unwrap();
    assert_eq!(
        data,
        "Edge\tb\tc\td\te\tf\nX1...datX___Y1...datY\t2\t4\t6\t8\t11\n"
    );
}

#[test]
fn legacy_files_keep_the_binary_defaults_and_write_the_imputed_inputs() {
    let work = tempdir().unwrap();
    let param = work.path().join("legacy");
    let raw = fs::read_to_string(INPUT)
        .unwrap()
        .replace("LOG_TRANSFORM_X = true\n", "")
        .replace("ZTRANS_X = true", "ZTRANS_X = false")
        .replace("ENRICHMENT = true", "ENRICHMENT = false");
    fs::write(&param, format!("{raw}\nCV_FOLD = 4\n")).unwrap();
    let modern = Config::read(&param).unwrap();
    let legacy = Config::read_legacy(&param).unwrap();
    assert!(!modern.log[0] && !modern.standardize[0]);
    assert!(legacy.log[0] && legacy.standardize[0]);
    assert_eq!((modern.folds, legacy.folds), (3, 4));
    assert_eq!(legacy.bg_prop, f64::from(0.2_f32));
    let out = work.path().join("data");
    let result = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .arg("run")
        .arg(&param)
        .arg(&out)
        .args(["--legacy", "--seed", "42"])
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(out.join("imputedData_dataX.txt").is_file());
    let transformed = "Ztransform_dataX.txt";
    assert_eq!(
        fs::read(out.join(transformed)).unwrap(),
        fs::read(
            Path::new(INPUT)
                .parent()
                .unwrap()
                .join("expected")
                .join(transformed)
        )
        .unwrap()
    );
}

#[test]
fn init_keeps_existing_files_and_legacy_params_round_trip() {
    let work = tempdir().unwrap();
    let root = work.path().join("project with spaces");
    let status = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .arg("init")
        .arg(&root)
        .status()
        .unwrap();
    assert!(status.success());
    for dir in [
        "bin",
        "Input",
        "Output",
        "iOmicsPASS/inputFiles",
        "iOmicsPASS/Output",
    ] {
        assert!(root.join(dir).is_dir());
    }
    let param = root.join("iOmicsPASS/input_param");
    let status = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .arg("params")
        .arg(&param)
        .args([
            "--legacy",
            "--x",
            "x",
            "--within",
            "within",
            "--phenotype",
            "y",
            "--standardize",
            "false",
            "--block-size",
            "1000000",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    iomicspass::init(&root).unwrap();
    let cfg = Config::read_legacy(&param).unwrap();
    assert!(!cfg.standardize[0]);
    assert_eq!(cfg.block_size, 1_000_000);
}

#[test]
fn exporting_the_example_keeps_existing_inputs() {
    let dir = tempdir().unwrap();
    iomicspass::init(dir.path()).unwrap();
    let base = dir.path().join("iOmicsPASS");
    let file = base.join("inputFiles/dataX.txt");
    fs::write(&file, "my data").unwrap();
    let error = iomicspass::export_tulip(dir.path()).unwrap_err();
    assert!(error.to_string().contains("dataX.txt"));
    assert_eq!(fs::read_to_string(file).unwrap(), "my data");
    assert!(!base.join("input_param_x").exists());
    assert!(!base.join("inputFiles/dataY.txt").exists());
}
