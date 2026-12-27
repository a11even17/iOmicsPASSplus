mod identifiers;
mod numeric;

pub(crate) use identifiers::Identifier;
pub(crate) use numeric::parse as parse_numeric;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub struct Table {
    pub header: csv::StringRecord,
    path: PathBuf,
    reader: csv::Reader<File>,
    data_start: csv::Position,
    identifiers: Option<identifiers::Columns>,
}

impl Table {
    pub fn open(path: &Path) -> Result<Self> {
        let table = Self::delimited(path, b'\t')?;
        // the app tries tabs first, then falls back to csv even if the upload has no extension
        if table.header.len() == 1 && table.header[0].contains(',') {
            return Self::delimited(path, b',');
        }
        Ok(table)
    }

    fn delimited(path: &Path, separator: u8) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(separator)
            .from_reader(file);
        let header = reader
            .headers()
            .map_err(|err| format_error(path, err))?
            .clone();
        if header.is_empty() {
            bail!("{}: missing header row", path.display());
        }
        Ok(Self {
            header,
            path: path.to_path_buf(),
            data_start: reader.position().clone(),
            identifiers: None,
            reader,
        })
    }

    pub(crate) fn rewind(&mut self) -> Result<()> {
        self.reader
            .seek(self.data_start.clone())
            .with_context(|| format!("rewinding {}", self.path.display()))
    }

    pub fn column(&self, name: &str) -> Result<usize> {
        self.header
            .iter()
            .position(|s| s == name)
            .with_context(|| format!("missing {name} in {}", self.path.display()))
    }

    pub fn read(&mut self, row: &mut csv::StringRecord) -> Result<bool> {
        let read = self
            .reader
            .read_record(row)
            .map_err(|err| format_error(&self.path, err))?;
        if read && let Some(ids) = &mut self.identifiers {
            ids.convert(row);
        }
        Ok(read)
    }
}

pub fn number(value: &str) -> Result<f64> {
    match value.trim() {
        "" | "NA" => Ok(f64::NAN),
        s => parse_numeric(s).with_context(|| format!("invalid numeric value {value:?}")),
    }
}

fn format_error(path: &Path, err: csv::Error) -> anyhow::Error {
    let loc = match err.position() {
        Some(pos) => {
            // rescan on error so crlf and blank lines still report the true line number
            let line = record_line(path, pos.byte()).unwrap_or_else(|| pos.line());
            format!("{}:{line}", path.display())
        }
        None => path.display().to_string(),
    };
    let msg = match err.kind() {
        csv::ErrorKind::UnequalLengths {
            expected_len, len, ..
        } => format!("{loc}: expected {expected_len} columns, found {len}"),
        _ => format!("{loc}: failed to read table record"),
    };
    anyhow::Error::new(err).context(msg)
}

fn record_line(path: &Path, start_byte: u64) -> Option<u64> {
    let mut reader = BufReader::new(File::open(path).ok()?);
    let mut line = 1u64;
    let mut offset = 0u64;
    let mut prev_cr = false;
    let mut buf = [0u8; 8192];

    loop {
        let n = reader.read(&mut buf).ok()?;
        if n == 0 {
            return Some(line);
        }
        for &b in &buf[..n] {
            if offset >= start_byte && !matches!(b, b'\r' | b'\n') {
                return Some(line);
            }
            match b {
                b'\r' => {
                    line += 1;
                    prev_cr = true;
                }
                b'\n' => {
                    if !prev_cr {
                        line += 1;
                    }
                    prev_cr = false;
                }
                _ => prev_cr = false,
            }
            offset += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::NamedTempFile;

    use super::*;

    fn write_temp(contents: &[u8]) -> NamedTempFile {
        let mut file = NamedTempFile::new().expect("create temp tsv");
        file.write_all(contents).expect("write temp tsv");
        file.flush().expect("flush temp tsv");
        file
    }

    fn record(fields: &[&str]) -> Vec<String> {
        fields.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn preserves_headers_identifiers_bom_quotes_crlf_and_order() {
        let data = b"\xef\xbb\xbfFeature Name\tS-2\t S 1 \t\"col\twith\ttab\"\t#meta\r\n\
gene-b \t1.5\tNA\t\"a\tb\"\t\r\n\
\" gene a\"\t\t-Inf\t+Inf\tInf\r\n";
        let file = write_temp(data);
        let mut table = Table::open(file.path()).expect("open tsv");

        assert_eq!(
            table.header.iter().collect::<Vec<_>>(),
            vec!["Feature Name", "S-2", " S 1 ", "col\twith\ttab", "#meta"]
        );

        let mut row = csv::StringRecord::new();
        let mut rows = Vec::new();
        while table.read(&mut row).expect("read row") {
            rows.push(row.iter().map(str::to_string).collect::<Vec<_>>());
        }

        assert_eq!(
            rows,
            vec![
                record(&["gene-b ", "1.5", "NA", "a\tb", ""]),
                record(&[" gene a", "", "-Inf", "+Inf", "Inf"]),
            ]
        );
    }

    #[test]
    fn detects_csv_uploads_and_preserves_commas_in_tsv_headers() {
        let file = write_temp(b"\xef\xbb\xbf\"id\",\"s,1\",\"s2\"\r\n\"x,1\",3,5\r\n");
        let mut table = Table::open(file.path()).unwrap();
        assert_eq!(table.header, vec!["id", "s,1", "s2"]);
        let mut row = csv::StringRecord::new();
        for _ in 0..2 {
            assert!(table.read(&mut row).unwrap());
            assert_eq!(row, vec!["x,1", "3", "5"]);
            assert!(!table.read(&mut row).unwrap());
            table.rewind().unwrap();
        }
        let file = write_temp(b"feature\ts,1\ts,2\nx\t1\t2\n");
        let table = Table::open(file.path()).unwrap();
        assert_eq!(table.header, vec!["feature", "s,1", "s,2"]);
    }

    #[test]
    fn fails_with_file_and_line_on_malformed_widths() {
        for (body, expected_line, expected_len) in [
            ("a\tb\tc\n1\t2\t3\n4\t5\n", 3, 2),
            ("a\tb\r\n1\t2\t3\r\n", 2, 3),
            ("a\tb\r\n\r\n1\t2\t3\r\n", 3, 3),
            ("a\tb\n\n1\t2\t3\n", 3, 3),
            ("\u{feff}a\tb\r\n1\t2\t3\r\n", 2, 3),
            ("\"a\nb\"\tc\n1\t2\t3\n", 3, 3),
        ] {
            let file = write_temp(body.as_bytes());
            let mut table = Table::open(file.path()).expect("open tsv");
            let mut row = csv::StringRecord::new();
            let err = loop {
                match table.read(&mut row) {
                    Ok(true) => continue,
                    Ok(false) => panic!("expected width error for {body:?}"),
                    Err(e) => break e,
                }
            };
            let msg = err.to_string();
            assert!(msg.contains(&file.path().display().to_string()), "{msg}");
            assert!(msg.contains(&format!(":{expected_line}:")), "{msg}");
            assert!(msg.contains(&format!("found {expected_len}")), "{msg}");
        }
    }

    #[test]
    fn rejects_empty_file_and_handles_header_only_and_blank_corner() {
        let empty = write_temp(b"");
        let err = Table::open(empty.path()).err().expect("empty file error");
        assert!(
            err.to_string()
                .contains(&empty.path().display().to_string())
        );

        let header_only = write_temp(b"\tSample A\tSample-B\n");
        let mut table = Table::open(header_only.path()).expect("open header only");
        assert_eq!(
            table.header.iter().collect::<Vec<_>>(),
            vec!["", "Sample A", "Sample-B"]
        );
        let mut row = csv::StringRecord::new();
        assert!(!table.read(&mut row).expect("eof after header"));
        assert!(row.is_empty());
    }

    #[test]
    fn parses_invalid_utf8_with_location() {
        let file = write_temp(b"id\tval\nbad\t\xff\n");
        let mut table = Table::open(file.path()).expect("open tsv");
        let mut row = csv::StringRecord::new();
        let err = table.read(&mut row).expect_err("utf8 error");
        let msg = format!("{err:#}");
        assert!(msg.contains(&file.path().display().to_string()), "{msg}");
        assert!(msg.contains(":2:"), "{msg}");
    }

    #[test]
    fn parses_numbers_and_reports_invalid_values() {
        assert!(number("").expect("empty").is_nan());
        assert!(number("  ").expect("spaces").is_nan());
        assert!(number("NA").expect("NA").is_nan());
        assert!(number("NaN").expect("NaN").is_nan());
        assert_eq!(number("Inf").expect("Inf"), f64::INFINITY);
        assert_eq!(number("+Inf").expect("+Inf"), f64::INFINITY);
        assert_eq!(number("-Inf").expect("-Inf"), f64::NEG_INFINITY);
        assert_eq!(number(" -1.25e2 ").expect("scientific"), -125.0);
        assert_eq!(number("0").expect("zero"), 0.0);

        let err = number("not-a-num").expect_err("invalid number");
        assert!(err.to_string().contains("not-a-num"), "{err}");
    }
}
