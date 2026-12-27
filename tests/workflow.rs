#![cfg(unix)]

use std::fs;
use std::path::Path;
use std::process::Command;

use tempfile::tempdir;

fn example(doc: &str, number: usize, dir: &Path) {
    let fence = "```";
    let script = doc
        .split(&format!("{fence}sh\n"))
        .nth(number)
        .unwrap()
        .split_once(fence)
        .unwrap()
        .0;
    // cargo already built the binary, keep the commands and arguments straight from the guide
    let script = script
        .trim_start_matches("cargo build --release --locked\n")
        .replace("bin=target/release/iomicspass", "bin=\"$IOMICS_BIN\"")
        .replace("$(mktemp -d)", "\"$IOMICS_OUTPUT\"");
    let output = Command::new("sh")
        .args(["-eu", "-c", &script])
        .env("IOMICS_BIN", env!("CARGO_BIN_EXE_iomicspass"))
        .env("IOMICS_OUTPUT", dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn readme_runs_the_seeded_discovery_example() {
    let dir = tempdir().unwrap();
    example(include_str!("../README.md"), 1, dir.path());
    assert!(dir.path().join("CVplot_Penalty.pdf").is_file());
    assert_eq!(
        fs::read_to_string(dir.path().join("PredictiveEdges_Parameters.txt")).unwrap(),
        include_str!("fixtures/discovery/expected/PredictiveEdges_Parameters.txt")
    );
}

#[test]
fn guide_fits_a_network_and_reloads_the_saved_model() {
    let work = tempdir().unwrap();
    let dir = work.path().join("model with spaces");
    fs::create_dir(&dir).unwrap();
    example(include_str!("../RUST.md"), 1, &dir);
    for name in [
        "calibration/CalibrationScores_glasso.csv",
        "priors.tsv",
        "results/PredictiveEdges_Parameters.txt",
        "predictions.tsv",
    ] {
        let expected =
            Path::new("tests/fixtures/network/expected").join(Path::new(name).file_name().unwrap());
        assert_eq!(
            fs::read_to_string(dir.join(name)).unwrap(),
            fs::read_to_string(expected).unwrap(),
            "{name}"
        );
    }
    for name in ["cv.pdf", "results/CVplot_Penalty.pdf"] {
        assert!(fs::read(dir.join(name)).unwrap().starts_with(b"%PDF-"));
    }
}

#[test]
fn guide_runs_all_three_pathway_tests() {
    let work = tempdir().unwrap();
    example(include_str!("../RUST.md"), 2, work.path());
    for (file, count, column) in [
        ("genes.tsv", 8, "Enriched_Genesize"),
        ("edges.tsv", 6, "Enriched_Edgesize"),
        ("adjusted.tsv", 6, "NumEdgesformed_inbg"),
    ] {
        let table = fs::read_to_string(work.path().join(file)).unwrap();
        let mut rows = table.lines();
        assert!(
            rows.next().unwrap().split('\t').any(|s| s == column),
            "{file}"
        );
        assert_eq!(rows.count(), count, "{file}");
    }
}

#[test]
fn guide_unpacks_the_full_example_and_runs_each_fit() {
    let work = tempdir().unwrap();
    let dir = work.path().join("tulip example");
    example(include_str!("../RUST.md"), 3, &dir);
    for (tag, selected) in [("x", 44), ("xy", 329), ("cv", 349)] {
        let file = dir.join(format!("results-{tag}/PredictiveEdges_Parameters.txt"));
        assert_eq!(
            fs::read_to_string(file).unwrap().lines().count(),
            selected + 1
        );
    }
    assert_eq!(
        fs::read_to_string(dir.join("results-cv/SampleClass_Probabilities.txt")).unwrap(),
        include_str!("fixtures/network/expected/tulip-cv-probabilities.txt")
    );
    let inputs = dir.join("iOmicsPASS/inputFiles");
    for (name, rows) in [
        ("dataX.txt", 266),
        ("dataY.txt", 263),
        ("clinical.tsv", 17),
        ("raw_features.tsv", 529),
        ("pathwayF.txt", 285181),
        ("network_Within.txt", 4926),
        ("network_Between.txt", 8533),
        ("subtypeF.txt", 17),
    ] {
        let table = fs::read_to_string(inputs.join(name)).unwrap();
        assert_eq!(table.lines().count(), rows + 1, "{name}");
    }
}
