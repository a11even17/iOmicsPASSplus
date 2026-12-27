use std::borrow::Cow;

use anyhow::Result;
use csv::StringRecord;

use super::Table;
use crate::output::RNum;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Identifier {
    Unknown,
    Logical,
    Integer,
    Real,
    Text,
}

impl Identifier {
    pub(crate) fn infer<'a>(values: impl Iterator<Item = &'a str>) -> Self {
        let mut kind = Self::Unknown;
        for value in values {
            kind = kind.observe(value);
            if kind == Self::Text {
                break;
            }
        }
        kind
    }

    fn observe(self, value: &str) -> Self {
        use Identifier::*;
        if self == Text || matches!(value, "" | "NA") {
            return self;
        }
        let kind = if matches!(value, "T" | "F" | "TRUE" | "FALSE") {
            Logical
        } else if value.trim().parse::<i32>().is_ok_and(|v| v != i32::MIN) {
            Integer
        } else if value.trim().parse::<f64>().is_ok() {
            Real
        } else {
            Text
        };
        match (self, kind) {
            (Unknown, k) => k,
            (Real, Integer) | (Integer, Real) => Real,
            (a, b) if a == b => a,
            _ => Text,
        }
    }

    pub(crate) fn read(self, s: &str) -> Cow<'_, str> {
        use Identifier::*;
        match (self, s) {
            (Text, _) | (_, "NA") => s.into(),
            (_, "") => "NA".into(),
            (Logical, "T") => "TRUE".into(),
            (Logical, "F") => "FALSE".into(),
            (Integer, _) => {
                let raw = s.strip_prefix('-').unwrap_or(s);
                if (raw.starts_with('0') && s != "0") || s.starts_with('+') || s.trim() != s {
                    return s
                        .trim()
                        .parse::<i32>()
                        .map_or_else(|_| s.into(), |v| v.to_string().into());
                }
                s.into()
            }
            (Real, "NaN") => s.into(),
            (Real, _) => s
                .trim()
                .parse::<f64>()
                .map_or_else(|_| s.into(), |v| RNum(v).to_string().into()),
            _ => s.into(),
        }
    }
}

pub(super) struct Columns {
    kinds: Vec<Identifier>,
    buffer: StringRecord,
}

impl Columns {
    pub(super) fn convert(&mut self, row: &mut StringRecord) {
        let mut changed = false;
        for (i, (&kind, value)) in self.kinds.iter().zip(row.iter()).enumerate() {
            let name = kind.read(value);
            if !changed {
                if name == value {
                    continue;
                }
                // copy a row only if an identifier actually changes
                changed = true;
                self.buffer.clear();
                self.buffer.extend(row.iter().take(i));
            }
            self.buffer.push_field(&name);
        }
        if changed {
            self.buffer.extend(row.iter().skip(self.kinds.len()));
            std::mem::swap(row, &mut self.buffer);
        }
    }
}

impl Table {
    // read.delim infers each column before rcpp sees the labels, so one text id keeps every leading zero
    pub(crate) fn input(path: &std::path::Path, columns: usize) -> Result<Self> {
        let mut table = Self::open(path)?;
        if !table.reader.get_ref().metadata()?.is_file() {
            return Ok(table);
        }
        let mut kinds = vec![Identifier::Unknown; columns.min(table.header.len())];
        let mut row = StringRecord::new();
        while !kinds.is_empty() && table.read(&mut row)? {
            for (kind, value) in kinds.iter_mut().zip(&row) {
                *kind = kind.observe(value);
            }
            while kinds.last() == Some(&Identifier::Text) {
                kinds.pop();
            }
        }
        table.rewind()?;
        if !kinds.is_empty() {
            table.identifiers = Some(Columns { kinds, buffer: row });
        }
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn infer_ids_by_column_before_converting_rows() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        write!(
            file,
            "id\tgene\tclass\tscore\tvalue\n001\t0002\tT\t1e5\t0.0\n003\tBRCA1\tF\t1.00\t0004\n"
        )
        .unwrap();
        let mut table = Table::input(file.path(), 4).unwrap();
        let mut row = StringRecord::new();
        assert!(table.read(&mut row).unwrap());
        assert_eq!(row, vec!["1", "0002", "TRUE", "1e+05", "0.0"]);
        assert!(table.read(&mut row).unwrap());
        assert_eq!(row, vec!["3", "BRCA1", "FALSE", "1", "0004"]);
        let mut table = Table::open(file.path()).unwrap();
        assert!(table.read(&mut row).unwrap());
        assert_eq!(&row[0], "001");
    }
}
