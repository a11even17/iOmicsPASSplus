use std::fs;
use std::path::Path;
use std::process::Command;

use iomicspass::Config;
use iomicspass::enrichment::{Analysis, Background, Correction, Direction, Layer, Options, enrich};
use tempfile::tempdir;

const INPUT: &str = "tests/fixtures/discovery/expected";
const PARAMS: &str = "tests/fixtures/discovery/input_param";

#[test]
fn adjusts_each_direction_before_combining_saved_results() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("table.tsv");
    let status = Command::new(env!("CARGO_BIN_EXE_iomicspass"))
        .args(["enrich", "discovery", INPUT])
        .arg(&output)
        .args(["--group", "amber", "--p-value", "1", "--fdr", "0.8"])
        .status()
        .unwrap();
    assert!(status.success());
    let result = fs::read_to_string(&output).unwrap();
    assert!(result.ends_with("P2\tpathway P2\t0.315789\t4\t3\t0.75\t3\t2\tC;E;G\tup\t0.761904\nP4\tpathway P4\t0.380952\t2\t2\t1\t1\t1\tB;C\tup\t0.761904\n"));
    assert_eq!(result.lines().count(), 3);
}

#[test]
fn network_sizes_count_unique_background_pairs_including_unmeasured_genes() {
    let dir = tempdir().unwrap();
    let edges = dir.path().join("selected.txt");
    fs::write(&edges, "NodeA\tNodeB\tG_dir\nA...datX\tB...datY\tup\nB...datX\tA...datX\tup\nC...datX\tD...datX\tup\nA...datX\tC...datX\tdown\n").unwrap();
    let mut cfg = Config::default();
    for (file, slot, rows) in [
        (
            "pw",
            &mut cfg.pathway,
            "A\tP\tfirst\nB\tP\tsecond\nC\tP\tsecond\nA\tP\tthird\n",
        ),
        ("x", &mut cfg.within, "A\tB\t1\nA\tC\t-1\nB\tA\t1\n"),
        ("y", &mut cfg.between, "B\tA\t1\nC\tB\t1\nD\tF\t1\n"),
    ] {
        let path = dir.path().join(file);
        fs::write(&path, format!("a\tb\tc\n{rows}")).unwrap();
        *slot = Some(path);
    }
    let opts = Options {
        group: "G".into(),
        ..Default::default()
    };
    let result = enrich(Analysis::Network, &edges, &cfg, &opts).unwrap();
    assert!(result.fallback);
    assert_eq!(result.rows.len(), 2);
    for (row, genes) in result.rows.iter().zip(["A;B", "A;C"]) {
        assert_eq!(row.annotation, "first");
        assert_eq!(row.genes, genes);
        assert_eq!((row.size, row.hits), (3, 1));
        assert!((row.p_value - 0.75).abs() < 1e-15);
    }
}

#[test]
fn gene_enrichment_uses_the_layer_and_the_entire_pathway_background() {
    let dir = tempdir().unwrap();
    let edges = dir.path().join("selected.txt");
    fs::write(
        &edges,
        "NodeA\tNodeB\tG_dir\nA...datX\tB...datY\tup\nA...datX\tC...datX\tdown\n",
    )
    .unwrap();
    let path = dir.path().join("pathways");
    fs::write(
        &path,
        "gene\tid\tname\nA\tA:1\tone\nB\tA:1\tone\nB\tA:1\tone\nC\tB:2\ttwo\nD\tB:2\ttwo\n",
    )
    .unwrap();
    let cfg = Config {
        pathway: Some(path),
        ..Default::default()
    };
    let mut opts = Options {
        group: "G".into(),
        class: Some("A".into()),
        background: Background::Pathway,
        direction: Direction::Up,
        layer: Layer::Y,
        min_genes: 1,
        correction: Correction::None,
        p_value: 1.,
        fdr: 0.,
        ..Default::default()
    };
    let result = enrich(Analysis::Gene, &edges, &cfg, &opts).unwrap();
    assert!(!result.fallback);
    assert_eq!(result.rows.len(), 1);
    assert_eq!(result.rows[0].genes, "B");
    assert!((result.rows[0].p_value - 0.5).abs() < 1e-15);
    opts.layer = Layer::Both;
    let result = enrich(Analysis::Gene, &edges, &cfg, &opts).unwrap();
    assert_eq!(result.rows[0].genes, "A;B");
    assert!((result.rows[0].p_value - 1. / 6.).abs() < 1e-15);
}

#[test]
fn no_signal_writes_the_empty_r_table() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("empty.tsv");
    let opts = Options {
        group: "amber".into(),
        layer: Layer::Y,
        background: Background::Pathway,
        ..Default::default()
    };
    let cfg = Config::read(Path::new(PARAMS)).unwrap();
    let result = enrich(Analysis::Gene, Path::new(INPUT), &cfg, &opts).unwrap();
    assert!(!result.fallback);
    result.write(&path).unwrap();
    assert_eq!(fs::read_to_string(path).unwrap(), "\n");
}
