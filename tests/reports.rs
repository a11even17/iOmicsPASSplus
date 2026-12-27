use std::fs;
use std::io::BufReader;
use std::path::Path;

use iomicspass::network::{Layer, NetworkOptions, Reports, infer};
use iomicspass::report::plot_cv;

fn pdf(path: &Path, size: &str, labels: &[&str]) {
    let bytes = fs::read(path).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.starts_with("%PDF-"));
    assert!(text.contains(&format!("/MediaBox [0 0 {size}]")));
    for label in labels {
        assert!(
            text.contains(label),
            "missing {label} from {}",
            path.display()
        );
    }
}

fn dimensions(path: &Path, size: (u32, u32)) {
    let file = BufReader::new(fs::File::open(path).unwrap());
    let reader = png::Decoder::new(file).read_info().unwrap();
    let info = reader.info();
    assert_eq!(info.size(), size);
    let dims = info.pixel_dims.unwrap();
    assert_eq!((dims.xppu, dims.yppu), (11811, 11811));
}

#[test]
fn plots_the_first_minimum_and_last_threshold_inside_one_sd() {
    let temp = tempfile::tempdir().unwrap();
    let input = Path::new("tests/fixtures/discovery/expected/CVerrors.txt");
    let output = temp.path().join("CVplot_Penalty.pdf");
    plot_cv(input, &output, false).unwrap();
    pdf(
        &output,
        "504 360",
        &[
            "Minimum Threshold = 0",
            "Selected Edges = 21",
            "Threshold = 3.254",
            "Selected Edges = 7",
            "blue_sky",
        ],
    );
    plot_cv(input, &output, true).unwrap();
    pdf(&output, "504 360", &["Min Threshold=0", "Edges=21"]);
}

#[test]
fn unicode_class_labels_have_searchable_glyphs() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("CVerrors.txt");
    let data = include_str!("fixtures/discovery/expected/CVerrors.txt")
        .replace("amber", "α-cell")
        .replace("blue_sky", "β-cell");
    fs::write(&input, data).unwrap();
    let output = dir.path().join("CVplot_Penalty.pdf");
    plot_cv(&input, &output, false).unwrap();
    pdf(
        &output,
        "504 360",
        &[
            "/ToUnicode",
            "/FontFile2",
            "<03B1>",
            "<03B2>",
            "/ActualText",
        ],
    );
}

#[test]
fn network_reports_use_the_original_dimensions_and_tags() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let layers = ["X", "Y"].map(|name| Layer {
        name: name.into(),
        path: format!("tests/fixtures/network/{name}.tsv").into(),
    });
    let mut opts = NetworkOptions {
        reports: Reports {
            tag: Some("test".into()),
            pca: true,
            outliers: true,
            calibration: true,
            covariance: false,
        },
        num_lambda: 6,
        folds: 3,
        ..Default::default()
    };
    infer(&layers, dir, &opts).unwrap();
    pdf(
        &dir.join("PCAplot_test.pdf"),
        "1188 360",
        &["PCA on all data", "PCA on Y data", "29.2%"],
    );
    pdf(
        &dir.join("Boxplot_outliers_test.pdf"),
        "864 720",
        &["X data", "Y data"],
    );
    pdf(
        &dir.join("CalibrationPlots_glasso_test.pdf"),
        "828 864",
        &["extended-BIC", "3-fold Cross-validation", "Lambda = 0.344"],
    );
    opts.lambda = Some(0.2);
    opts.reports.covariance = true;
    infer(&layers, dir, &opts).unwrap();
    dimensions(
        &dir.join("Heatmap_CrossCovarianceMatrix_test.png"),
        (3000, 2550),
    );
    dimensions(&dir.join("Plots_glasso_test.png"), (4200, 3600));
    opts.prior = Some("tests/fixtures/network/prior.tsv".into());
    infer(&layers, dir, &opts).unwrap();
    dimensions(&dir.join("Plots_Hybridmethod_test.png"), (4950, 3000));
}

#[test]
fn image_exports_preserve_the_app_dimensions_and_resolution() {
    use iomicspass::enrichment::{Analysis, Options, enrich};
    use iomicspass::report::{plot_cv_image, plot_enrichment};
    let work = tempfile::tempdir().unwrap();
    let input = Path::new("tests/fixtures/discovery/expected");
    let png = work.path().join("plot.png");
    let jpeg = work.path().join("plot.jpg");
    let check = |size| {
        let file = BufReader::new(fs::File::open(&png).unwrap());
        let reader = png::Decoder::new(file).read_info().unwrap();
        let info = reader.info();
        assert_eq!(info.size(), size);
        let dims = info.pixel_dims.unwrap();
        assert_eq!((dims.xppu, dims.yppu), (7874, 7874));
    };
    let cv = input.join("CVerrors.txt");
    plot_cv_image(&cv, &png, Some(1.1), Some(2.6)).unwrap();
    check((1500, 1000));
    plot_cv_image(&cv, &jpeg, None, None).unwrap();
    let data = fs::read(&jpeg).unwrap();
    assert!(data.starts_with(&[0xff, 0xd8, 0xff, 0xe0]));
    assert_eq!(&data[13..18], &[1, 0, 200, 0, 200]);
    assert!(data.ends_with(&[0xff, 0xd9]));
    let cfg = iomicspass::Config::read(&input.with_file_name("input_param")).unwrap();
    let mut opts = Options {
        group: "amber".into(),
        min_genes: 2,
        ..Default::default()
    };
    for (min, width) in [(2, 1878), (100, 2000)] {
        opts.min_genes = min;
        let results = enrich(Analysis::Gene, input, &cfg, &opts).unwrap();
        plot_enrichment(&results, &opts, &png).unwrap();
        check((width, 1000));
    }
}
