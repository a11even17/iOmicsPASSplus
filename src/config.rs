use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use crate::output::RNum;

const MIN_THRES_SENTINEL: f64 = 1e6;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    // the original standalone executable and the rcpp wrapper have different input rules
    pub legacy: bool,
    pub x: PathBuf,
    pub phenotype: PathBuf,
    pub y: Option<PathBuf>,
    pub z: Option<PathBuf>,
    pub within: Option<PathBuf>,
    pub between: Option<PathBuf>,
    pub pathway: Option<PathBuf>,
    pub prior: Option<PathBuf>,
    // indexed in x, y, z order
    pub log: [bool; 3],
    pub standardize: [bool; 3],
    pub analyze_y: bool,
    pub analyze_z: bool,
    pub impute: bool,
    pub cross_validate: bool,
    pub enrichment: bool,
    pub use_prior: bool,
    pub k: usize,
    pub block_size: usize,
    pub folds: usize,
    pub min_bg_size: usize,
    pub min_sig_size: usize,
    pub min_obs: usize,
    pub min_thres: Option<f64>,
    pub bg_prop: f64,
    pub min_prop: f64,
    pub normalize_by: char,
}

// the r wrapper and the parameter generator have different defaults
impl Default for Config {
    fn default() -> Self {
        Self {
            legacy: false,
            x: PathBuf::new(),
            phenotype: PathBuf::new(),
            y: None,
            z: None,
            within: None,
            between: None,
            pathway: None,
            prior: None,
            log: [false; 3],
            standardize: [true; 3],
            analyze_y: false,
            analyze_z: false,
            impute: false,
            cross_validate: true,
            enrichment: true,
            use_prior: false,
            k: 10,
            block_size: 1500,
            folds: 10,
            min_bg_size: 1,
            min_sig_size: 3,
            min_obs: 1,
            min_thres: None,
            bg_prop: 0.5,
            min_prop: 0.5,
            normalize_by: 'Y',
        }
    }
}

impl Config {
    pub fn read(path: &Path) -> Result<Self> {
        Self::read_options(path, false)
    }

    pub fn read_legacy(path: &Path) -> Result<Self> {
        Self::read_options(path, true)
    }

    fn read_options(path: &Path, legacy: bool) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read config '{}'", path.display()))?;
        let mut cfg = Self {
            legacy,
            log: [legacy; 3],
            ..Self::default()
        };
        let mut seen = HashSet::new();

        for (idx, raw) in content.lines().enumerate() {
            let line_no = idx + 1;
            let line = if idx == 0 {
                raw.strip_prefix('\u{feff}').unwrap_or(raw)
            } else {
                raw
            }
            .trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // split on first '=' so paths containing '=' stay intact
            let (raw_key, raw_val) = line
                .split_once('=')
                .with_context(|| format!("{}:{line_no}: missing '='", path.display()))?;
            let key = raw_key.trim();
            let val = raw_val.trim();
            if key.is_empty() {
                bail!("{}:{line_no}: empty parameter name", path.display());
            }

            // named lookups in r take the first matching entry
            if !legacy && !seen.insert(key) {
                continue;
            }
            // the binary only reads Z_TRANSFORM, so a ZTRANS flag leaves its default in place
            if legacy && matches!(key, "ZTRANS_X" | "ZTRANS_Y" | "ZTRANS_Z") {
                continue;
            }
            if !cfg
                .apply(key, val)
                .with_context(|| format!("{}:{line_no}: invalid value for {key}", path.display()))?
                && !legacy
            {
                bail!("{}:{line_no}: unknown parameter '{key}'", path.display());
            }
        }

        cfg.validate()
            .with_context(|| format!("invalid config '{}'", path.display()))?;
        Ok(cfg)
    }

    // keep the same order as the r parameter files
    pub fn write(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let mut out = String::new();
        let flags = if self.legacy {
            ["Z_TRANSFORM_X", "Z_TRANSFORM_Y", "Z_TRANSFORM_Z"]
        } else {
            ["ZTRANS_X", "ZTRANS_Y", "ZTRANS_Z"]
        };
        let count = |n: usize| {
            if self.legacy {
                n.to_string()
            } else {
                RNum(n as f64).to_string()
            }
        };

        push_path(&mut out, "DATA_X", &self.x)?;
        push_kv(&mut out, flags[0], self.standardize[0]);
        push_kv(&mut out, "LOG_TRANSFORM_X", self.log[0]);
        push_path(&mut out, "SUBTYPE_FILE", &self.phenotype)?;

        if self.enrichment
            && let Some(pathway) = &self.pathway
        {
            push_path(&mut out, "MODULE_FILE", pathway)?;
        }
        if let Some(y) = &self.y {
            push_path(&mut out, "DATA_Y", y)?;
            push_kv(&mut out, flags[1], self.standardize[1]);
            push_kv(&mut out, "LOG_TRANSFORM_Y", self.log[1]);
        }
        if let Some(z) = &self.z {
            push_path(&mut out, "DATA_Z", z)?;
            push_kv(&mut out, flags[2], self.standardize[2]);
            push_kv(&mut out, "LOG_TRANSFORM_Z", self.log[2]);
        }
        if let Some(within) = &self.within {
            push_path(&mut out, "NETWORK_WITHIN", within)?;
        }
        if let Some(between) = &self.between {
            push_path(&mut out, "NETWORK_BTW", between)?;
        }
        if let Some(prior) = &self.prior {
            push_path(&mut out, "PRIOR_FILE", prior)?;
        }

        push_kv(&mut out, "KNN_IMPUTE", self.impute);
        push_kv(&mut out, "KNN_K", count(self.k));
        push_kv(&mut out, "MAX_BLOCKSIZE", count(self.block_size));
        push_kv(&mut out, "CROSS_VALIDATION", self.cross_validate);
        push_kv(&mut out, "CV_FOLD", count(self.folds));
        push_kv(&mut out, "BACKGROUND_PROP", RNum(self.bg_prop));
        push_kv(&mut out, "ENRICHMENT", self.enrichment);
        push_kv(&mut out, "MINBG_SIZE", count(self.min_bg_size));
        push_kv(&mut out, "MINSIG_SIZE", count(self.min_sig_size));
        push_kv(&mut out, "ANALYZE_Y", self.analyze_y);
        push_kv(&mut out, "ANALYZE_Z", self.analyze_z);
        push_kv(&mut out, "USE_PRIOR", self.use_prior);

        if self.z.is_some() || self.analyze_z {
            push_kv(&mut out, "NORMALIZE_ZBY", self.normalize_by);
        }
        if let Some(min_thres) = self.min_thres
            && min_thres != MIN_THRES_SENTINEL
        {
            push_kv(&mut out, "MIN_THRES", RNum(min_thres));
        }
        push_kv(&mut out, "MIN_PROP", RNum(self.min_prop));
        push_kv(&mut out, "MIN_OBS", count(self.min_obs));

        fs::write(path, out).with_context(|| format!("failed to write config '{}'", path.display()))
    }

    pub fn validate(&self) -> Result<()> {
        if self.x.as_os_str().is_empty() {
            bail!("DATA_X is required");
        }
        if self.phenotype.as_os_str().is_empty() {
            bail!("SUBTYPE_FILE is required");
        }
        for (key, path) in [
            ("DATA_Y", &self.y),
            ("DATA_Z", &self.z),
            ("NETWORK_WITHIN", &self.within),
            ("NETWORK_BTW", &self.between),
            ("MODULE_FILE", &self.pathway),
            ("PRIOR_FILE", &self.prior),
        ] {
            if let Some(p) = path
                && p.as_os_str().is_empty()
            {
                bail!("{key} path cannot be empty");
            }
        }

        if self.within.is_none() && (!self.analyze_y || self.between.is_none()) {
            bail!("supply NETWORK_WITHIN or enable ANALYZE_Y with NETWORK_BTW");
        }
        if self.analyze_y {
            if self.y.is_none() {
                bail!("DATA_Y is required when ANALYZE_Y is true");
            }
            if self.between.is_none() {
                bail!("NETWORK_BTW is required when ANALYZE_Y is true");
            }
        }
        if self.analyze_z && self.z.is_none() {
            bail!("DATA_Z is required when ANALYZE_Z is true");
        }
        if self.use_prior && self.prior.is_none() {
            bail!("PRIOR_FILE is required when USE_PRIOR is true");
        }

        if !matches!(self.normalize_by, 'X' | 'Y') {
            bail!(
                "NORMALIZE_ZBY must be 'X' or 'Y', got '{}'",
                self.normalize_by
            );
        }
        check_unit_prop("BACKGROUND_PROP", self.bg_prop)?;
        check_unit_prop("MIN_PROP", self.min_prop)?;
        for (key, count) in [
            ("KNN_K", self.k),
            ("MAX_BLOCKSIZE", self.block_size),
            ("CV_FOLD", self.folds),
            ("MINBG_SIZE", self.min_bg_size),
            ("MINSIG_SIZE", self.min_sig_size),
            ("MIN_OBS", self.min_obs),
        ] {
            if count > i32::MAX as usize {
                bail!("{key} exceeds the R integer range");
            }
        }
        if let Some(t) = self.min_thres
            && (!t.is_finite() || t < 0.0)
        {
            bail!("MIN_THRES must be finite and non-negative, got {t}");
        }
        if self.k == 0 {
            bail!("KNN_K must be at least 1");
        }
        if self.block_size == 0 {
            bail!("MAX_BLOCKSIZE must be at least 1");
        }
        if !self.cross_validate && self.min_thres.is_none_or(|t| t == MIN_THRES_SENTINEL) {
            bail!("MIN_THRES is required when CROSS_VALIDATION is false");
        }
        if self.cross_validate && self.folds < 2 {
            bail!("CV_FOLD must be at least 2 when CROSS_VALIDATION is true");
        }

        Ok(())
    }

    // returns false for unknown keys so read can report them directly
    fn apply(&mut self, key: &str, val: &str) -> Result<bool> {
        // stoi stops at the first non-digit, including the exponent in scientific notation
        let count = |s: &str| {
            if self.legacy {
                let s = s.strip_prefix('+').unwrap_or(s);
                parse_usize(&s[..s.bytes().take_while(u8::is_ascii_digit).count()])
            } else {
                parse_usize(s)
            }
        };
        match key {
            "DATA_X" => self.x = parse_path(val)?,
            "SUBTYPE_FILE" => self.phenotype = parse_path(val)?,
            "DATA_Y" => self.y = Some(parse_path(val)?),
            "DATA_Z" => self.z = Some(parse_path(val)?),
            "NETWORK_WITHIN" => self.within = Some(parse_path(val)?),
            "NETWORK_BTW" => self.between = Some(parse_path(val)?),
            "MODULE_FILE" => self.pathway = Some(parse_path(val)?),
            "PRIOR_FILE" => self.prior = Some(parse_path(val)?),
            "LOG_TRANSFORM_X" => self.log[0] = parse_bool(val)?,
            "LOG_TRANSFORM_Y" => self.log[1] = parse_bool(val)?,
            "LOG_TRANSFORM_Z" => self.log[2] = parse_bool(val)?,
            // the standalone reader uses the longer spelling
            "ZTRANS_X" | "Z_TRANSFORM_X" => self.standardize[0] = parse_bool(val)?,
            "ZTRANS_Y" | "Z_TRANSFORM_Y" => self.standardize[1] = parse_bool(val)?,
            "ZTRANS_Z" | "Z_TRANSFORM_Z" => self.standardize[2] = parse_bool(val)?,
            "ANALYZE_Y" => self.analyze_y = parse_bool(val)?,
            "ANALYZE_Z" => self.analyze_z = parse_bool(val)?,
            "KNN_IMPUTE" => self.impute = parse_bool(val)?,
            "CROSS_VALIDATION" => self.cross_validate = parse_bool(val)?,
            "ENRICHMENT" => self.enrichment = parse_bool(val)?,
            "USE_PRIOR" => self.use_prior = parse_bool(val)?,
            "KNN_K" => self.k = count(val)?,
            "MAX_BLOCKSIZE" => self.block_size = count(val)?,
            "CV_FOLD" => self.folds = count(val)?,
            "MINBG_SIZE" => self.min_bg_size = count(val)?,
            "MINSIG_SIZE" => self.min_sig_size = count(val)?,
            "MIN_OBS" => self.min_obs = count(val)?,
            "MIN_THRES" => {
                let t = parse_f64(val, self.legacy)?;
                self.min_thres = (t != MIN_THRES_SENTINEL).then_some(t);
            }
            "BACKGROUND_PROP" if self.legacy => self.bg_prop = f64::from(val.parse::<f32>()?),
            "BACKGROUND_PROP" => self.bg_prop = parse_f64(val, self.legacy)?,
            "MIN_PROP" => self.min_prop = parse_f64(val, self.legacy)?,
            "NORMALIZE_ZBY" => self.normalize_by = parse_normalize_by(val)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn parse_path(val: &str) -> Result<PathBuf> {
    if val.is_empty() {
        bail!("path cannot be empty");
    }
    Ok(PathBuf::from(val))
}

fn parse_bool(val: &str) -> Result<bool> {
    match val.to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(anyhow!("expected 'true' or 'false', got '{val}'")),
    }
}

fn parse_usize(val: &str) -> Result<usize> {
    // createInputParam can write integer counts in scientific notation
    let x = parse_f64(val, false)?;
    if x.fract() != 0. || !(0.0..=i32::MAX as f64).contains(&x) {
        bail!("expected a non-negative R integer, got '{val}'");
    }
    Ok(x as usize)
}

fn parse_f64(val: &str, legacy: bool) -> Result<f64> {
    let v = if legacy {
        val.parse().ok()
    } else {
        crate::table::parse_numeric(val)
    }
    .with_context(|| format!("expected number, got '{val}'"))?;
    if !v.is_finite() {
        bail!("expected finite number, got '{val}'");
    }
    Ok(v)
}

fn parse_normalize_by(val: &str) -> Result<char> {
    match val {
        "X" | "x" => Ok('X'),
        "Y" | "y" => Ok('Y'),
        _ => Err(anyhow!("expected 'X' or 'Y', got '{val}'")),
    }
}

fn check_unit_prop(key: &str, val: f64) -> Result<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        bail!("{key} must be between 0 and 1, got {val}");
    }
    Ok(())
}

fn push_kv(out: &mut String, key: &str, val: impl std::fmt::Display) {
    let _ = writeln!(out, "{key} = {val}");
}

fn push_path(out: &mut String, key: &str, path: &Path) -> Result<()> {
    let s = path
        .to_str()
        .with_context(|| format!("path for {key} is not valid utf-8"))?;
    if s.contains(['\n', '\r']) {
        bail!("path for {key} must not contain newlines");
    }
    push_kv(out, key, s);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn minimal_config() -> Config {
        Config {
            x: PathBuf::from("dataX.txt"),
            phenotype: PathBuf::from("subtypeF.txt"),
            within: Some(PathBuf::from("network_Within.txt")),
            ..Default::default()
        }
    }

    #[test]
    fn round_trip_all_inputs() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("input_param");
        let cfg = Config {
            y: Some("y".into()),
            z: Some("z".into()),
            between: Some("b".into()),
            pathway: Some("pathway".into()),
            prior: Some("prior".into()),
            log: [true, false, true],
            standardize: [false, true, false],
            analyze_y: true,
            analyze_z: true,
            impute: true,
            cross_validate: false,
            use_prior: true,
            k: 7,
            block_size: 800,
            folds: 5,
            min_bg_size: 4,
            min_sig_size: 2,
            min_obs: 3,
            min_thres: Some(2.4),
            bg_prop: 0.2,
            min_prop: 0.8,
            normalize_by: 'X',
            ..minimal_config()
        };
        cfg.write(&path).unwrap();
        assert_eq!(Config::read(&path).unwrap(), cfg);
    }

    #[test]
    fn numeric_parameters_use_the_r_text_representation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("input_param");
        let cfg = Config {
            block_size: 1_000_000,
            min_thres: Some(1e-6),
            bg_prop: 1. / 3.,
            ..minimal_config()
        };
        cfg.write(&path).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("MAX_BLOCKSIZE = 1e+06\n"));
        assert!(text.contains("MIN_THRES = 1e-06\n"));
        assert!(text.contains("BACKGROUND_PROP = 0.333333333333333\n"));
        assert_eq!(Config::read(&path).unwrap().block_size, cfg.block_size);
    }

    #[test]
    fn read_defaults_and_legacy_aliases() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("input_param");
        minimal_config().write(&path).unwrap();
        let mut text = fs::read_to_string(&path).unwrap();
        assert!(!text.contains("MIN_THRES") && !text.contains("MODULE_FILE"));
        text = text.replace("ZTRANS_X = true", "Z_TRANSFORM_X = false");
        text.push_str("MIN_THRES=1e6\nMIN_THRES=2.4\n");
        fs::write(&path, text).unwrap();
        let cfg = Config::read(&path).unwrap();
        assert_eq!(cfg.min_thres, None);
        assert_eq!(cfg.standardize, [false, true, true]);
        assert_eq!((cfg.folds, cfg.k, cfg.block_size), (10, 10, 1500));
    }

    #[test]
    fn read_comments_whitespace_crlf_and_relative_paths() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("input_param");
        let content = "\u{feff}# header comment\r\n\
            \r\n\
              # indented comment\r\n\
            \tDATA_X\t=\trel dir/run=1#a.txt  \r\n\
            SUBTYPE_FILE=pheno file.txt\r\n\
            NETWORK_WITHIN = within.txt\r\n\
            LOG_TRANSFORM_X = TRUE\r\n\
            ZTRANS_X = False\r\n\
            NORMALIZE_ZBY = x";
        fs::write(&path, content).unwrap();

        let cfg = Config::read(&path).unwrap();
        assert_eq!(cfg.x, PathBuf::from("rel dir/run=1#a.txt"));
        assert_eq!(cfg.phenotype, PathBuf::from("pheno file.txt"));
        assert_eq!(cfg.within, Some(PathBuf::from("within.txt")));
        assert_eq!(cfg.log, [true, false, false]);
        assert_eq!(cfg.standardize, [false, true, true]);
        assert_eq!(cfg.normalize_by, 'X');
    }

    #[test]
    fn rejects_bad_syntax_and_values_with_context() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("bad_param");
        let base = "DATA_X = x.txt\nSUBTYPE_FILE = p.txt\nNETWORK_WITHIN = w.txt\n";

        let cases = [
            ("NO_EQUALS", "missing '='"),
            (" = value", "empty parameter name"),
            ("UNKNOWN_KEY = 1", "unknown parameter 'UNKNOWN_KEY'"),
            ("DATA_Y = ", "DATA_Y"),
            ("KNN_IMPUTE = yes", "KNN_IMPUTE"),
            ("CROSS_VALIDATION = 1", "CROSS_VALIDATION"),
            ("KNN_K = -3", "KNN_K"),
            ("MAX_BLOCKSIZE = 2.5", "MAX_BLOCKSIZE"),
            ("CV_FOLD = abc", "CV_FOLD"),
            ("MIN_THRES = NaN", "MIN_THRES"),
            ("BACKGROUND_PROP = inf", "BACKGROUND_PROP"),
            ("NORMALIZE_ZBY = Z", "NORMALIZE_ZBY"),
            ("NORMALIZE_ZBY = XY", "NORMALIZE_ZBY"),
        ];

        for (bad_line, expected) in cases {
            fs::write(&path, format!("{base}{bad_line}\n")).unwrap();
            let err = Config::read(&path).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(":4:") && msg.contains(expected),
                "line '{bad_line}' produced unexpected error: {msg}"
            );
        }
    }

    #[test]
    fn validate_enabled_inputs() {
        let mut cfg = minimal_config();
        cfg.analyze_y = true;
        assert!(cfg.validate().is_err());
        cfg.y = Some("dataY".into());
        assert!(cfg.validate().is_err());
        cfg.between = Some("between".into());
        cfg.analyze_z = true;
        assert!(cfg.validate().is_err());
        cfg.z = Some("dataZ".into());
        cfg.use_prior = true;
        assert!(cfg.validate().is_err());
        cfg.prior = Some("prior".into());
        cfg.cross_validate = false;
        assert!(cfg.validate().is_err());
        cfg.min_thres = Some(0.);
        cfg.validate().unwrap();
    }

    #[test]
    fn write_rejects_invalid_config_and_newline_path() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("out");

        assert!(Config::default().write(&path).is_err());
        assert!(!path.exists());

        let mut cfg = minimal_config();
        cfg.x = PathBuf::from("bad\npath.txt");
        assert!(cfg.write(&path).is_err());
        assert!(!path.exists());
    }
}
