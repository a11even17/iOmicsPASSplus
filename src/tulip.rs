use std::borrow::Cow;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use bzip2::read::BzDecoder;

use crate::Config;
use crate::output::{RNum, write_file};

// the six bundled files are rdx2 data frames with plain text, integer and double columns
const NAMED_PAIR: i32 = 0x402;
const DATA_FRAME: i32 = 0x313;
const NIL: i32 = 254;

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        let (data, rest) = self
            .0
            .split_at_checked(size)
            .context("truncated tulip data")?;
        self.0 = rest;
        Ok(data)
    }

    fn int(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.take(4)?.try_into()?))
    }

    fn text(&mut self) -> Result<&'a str> {
        ensure!(self.int()? & 255 == 9, "expected an r string");
        let len = self.int()?;
        if len == -1 {
            return Ok("NA");
        }
        Ok(std::str::from_utf8(self.take(len.try_into()?)?)?)
    }

    fn name(&mut self) -> Result<&'a str> {
        ensure!(self.int()? == 1, "expected a symbol");
        self.text()
    }

    fn column(&mut self) -> Result<Vec<Cow<'a, str>>> {
        let kind = self.int()?;
        let n = usize::try_from(self.int()?)?;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(match kind {
                16 => Cow::Borrowed(self.text()?),
                13 => match self.int()? {
                    i32::MIN => Cow::Borrowed("NA"),
                    x => Cow::Owned(x.to_string()),
                },
                14 => {
                    let value = f64::from_be_bytes(self.take(8)?.try_into()?);
                    Cow::Owned(RNum(value).to_string())
                }
                _ => bail!("unexpected tulip column type {kind}"),
            });
        }
        Ok(data)
    }

    fn frame(mut self) -> Result<Frame<'a>> {
        ensure!(
            self.take(7)? == b"RDX2\nX\n" && self.int()? == 2,
            "expected an rdx2 file"
        );
        self.take(8)?; // writer and minimum reader versions
        ensure!(self.int()? == NAMED_PAIR, "expected a named object");
        let name = self.name()?;
        ensure!(self.int()? == DATA_FRAME, "expected a data frame in {name}");
        let n = usize::try_from(self.int()?)?;
        let columns = (0..n).map(|_| self.column()).collect::<Result<Vec<_>>>()?;
        let rows = columns.first().context("empty tulip data")?.len();
        ensure!(
            columns.iter().all(|col| col.len() == rows),
            "unequal column lengths in {name}"
        );
        let mut names = Vec::new();
        loop {
            match self.int()? {
                NIL => break,
                NAMED_PAIR => {}
                _ => bail!("unknown attribute in {name}"),
            }
            let key = self.name()?;
            let values = self.column()?;
            if key == "names" {
                names = values;
            }
        }
        ensure!(
            self.int()? == NIL && self.0.is_empty(),
            "unexpected extra object in {name}"
        );
        ensure!(names.len() == n, "missing column names in {name}");
        Ok(Frame {
            names,
            columns,
            rows,
        })
    }
}

struct Frame<'a> {
    names: Vec<Cow<'a, str>>,
    columns: Vec<Vec<Cow<'a, str>>>,
    rows: usize,
}

impl Frame<'_> {
    fn write(&self, out: &mut impl Write, first: Option<&str>, header: bool) -> Result<()> {
        if header {
            write!(out, "{}", first.unwrap_or(&self.names[0]))?;
            for name in &self.names[1..] {
                write!(out, "\t{name}")?;
            }
            writeln!(out)?;
        }
        for i in 0..self.rows {
            write!(out, "{}", self.columns[0][i])?;
            for col in &self.columns[1..] {
                write!(out, "\t{}", col[i])?;
            }
            writeln!(out)?;
        }
        Ok(())
    }
}

fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    BzDecoder::new(data).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn tables(dir: &Path) -> Result<()> {
    let x = unpack(include_bytes!("../data/Tulip_Protein.rda"))?;
    let y = unpack(include_bytes!("../data/Tulip_microRNA.rda"))?;
    let patients = unpack(include_bytes!("../data/PhenotypeFile.rda"))?;
    let x = Reader(&x).frame()?;
    let y = Reader(&y).frame()?;
    let patients = Reader(&patients).frame()?;
    ensure!(
        x.names[1..] == y.names[1..] && x.names[1..] == patients.columns[0],
        "tulip sample ids don't match"
    );

    for (name, frame, first) in [
        ("dataX.txt", &x, None),
        ("dataY.txt", &y, None),
        ("subtypeF.txt", &patients, None),
        ("clinical.tsv", &patients, Some("ID")),
    ] {
        write_file(&dir.join(name), |out| frame.write(out, first, true))?;
    }
    write_file(&dir.join("raw_features.tsv"), |out| {
        x.write(out, Some("Feature"), true)?;
        y.write(out, None, false)
    })?;
    for (name, data) in [
        (
            "network_Within.txt",
            include_bytes!("../data/PPI_network.rda").as_slice(),
        ),
        (
            "network_Between.txt",
            include_bytes!("../data/TargetScan_network.rda").as_slice(),
        ),
        (
            "pathwayF.txt",
            include_bytes!("../data/bioPathways.rda").as_slice(),
        ),
    ] {
        let bytes = unpack(data)?;
        let frame = Reader(&bytes).frame()?;
        write_file(&dir.join(name), |out| frame.write(out, None, true))?;
    }
    Ok(())
}

pub fn export_tulip(directory: &Path) -> Result<[PathBuf; 3]> {
    let base = directory.join("iOmicsPASS");
    fs::create_dir_all(base.join("inputFiles"))?;
    let base = base.canonicalize()?;
    let inputs = base.join("inputFiles");
    let stage = tempfile::tempdir_in(&base)?;
    let files = stage.path().join("inputFiles");
    fs::create_dir(&files)?;
    tables(&files)?;

    // the three examples use createInputParam's defaults and absolute paths
    let names = ["input_param_x", "input_param_xy", "input_param_cv"];
    let mut cfg = Config {
        x: inputs.join("dataX.txt"),
        phenotype: inputs.join("subtypeF.txt"),
        within: Some(inputs.join("network_Within.txt")),
        log: [true; 3],
        cross_validate: false,
        enrichment: false,
        block_size: 1000,
        folds: 5,
        min_bg_size: 3,
        min_sig_size: 1,
        min_obs: 5,
        min_thres: Some(2.4),
        bg_prop: 0.2,
        min_prop: 0.8,
        ..Config::default()
    };
    cfg.write(&stage.path().join(names[0]))?;
    cfg.y = Some(inputs.join("dataY.txt"));
    cfg.between = Some(inputs.join("network_Between.txt"));
    cfg.pathway = Some(inputs.join("pathwayF.txt"));
    cfg.analyze_y = true;
    cfg.enrichment = true;
    cfg.min_thres = Some(1.8);
    cfg.write(&stage.path().join(names[1]))?;
    cfg.cross_validate = true;
    cfg.min_thres = None;
    cfg.write(&stage.path().join(names[2]))?;

    // don't replace a user's inputs when exporting into an existing project
    let mut pending = Vec::new();
    for dir in [&files, stage.path()] {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_file() {
                let dest = base.join(path.strip_prefix(stage.path())?);
                ensure!(
                    !dest.try_exists()?,
                    "file already exists: {}",
                    dest.display()
                );
                pending.push((path, dest));
            }
        }
    }
    for (path, dest) in pending {
        tempfile::TempPath::try_from_path(path)?
            .persist_noclobber(&dest)
            .with_context(|| format!("saving {}", dest.display()))?;
    }
    Ok(names.map(|name| base.join(name)))
}
