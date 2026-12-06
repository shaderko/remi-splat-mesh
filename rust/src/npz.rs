//! Minimal `.npz` (ZIP + NPY) reader.
//!
//! Supports what NumPy writes for splat archives: a ZIP central directory with
//! either stored or DEFLATE entries, each containing a standard `.npy` array
//! (`float32`/`float64` and integer dtypes). It works on a byte slice, so the
//! same code runs natively and in wasm.
//!
//! ZIP64 is deliberately unsupported (would require >4 GiB entries).

use std::collections::HashMap;

use crate::error::{Error, Result};

const EOCD_SIG: u32 = 0x0605_4b50;
const CENTRAL_SIG: u32 = 0x0201_4b50;
const LOCAL_SIG: u32 = 0x0403_4b50;

fn read_u16(data: &[u8], offset: usize) -> Result<u16> {
    data.get(offset..offset + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| Error::parse("truncated zip header"))
}

fn read_u32(data: &[u8], offset: usize) -> Result<u32> {
    data.get(offset..offset + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| Error::parse("truncated zip header"))
}

struct Entry {
    method: u16,
    compressed_size: usize,
    uncompressed_size: usize,
    local_offset: usize,
}

/// A parsed `.npz` archive backed by a byte slice.
pub struct NpzArchive<'a> {
    data: &'a [u8],
    entries: HashMap<String, Entry>,
}

impl<'a> NpzArchive<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self> {
        if data.len() < 22 {
            return Err(Error::parse("npz is too short"));
        }

        // Locate the end-of-central-directory record (may be followed by a
        // comment). Search backwards and keep the first record whose directory
        // lies inside the file.
        let search_start = data.len().saturating_sub(65_557);
        let mut eocd = None;
        for pos in (search_start..=data.len() - 4).rev() {
            if read_u32(data, pos).ok() != Some(EOCD_SIG) {
                continue;
            }
            let directory_offset = read_u32(data, pos + 16)? as usize;
            let directory_size = read_u32(data, pos + 12)? as usize;
            if directory_offset
                .checked_add(directory_size)
                .is_some_and(|end| end <= data.len())
            {
                eocd = Some(pos);
                break;
            }
        }
        let eocd = eocd.ok_or_else(|| Error::parse("npz zip directory not found"))?;

        let total = read_u16(data, eocd + 10)? as usize;
        let directory_offset = read_u32(data, eocd + 16)? as usize;
        if total == 0xFFFF || directory_offset == 0xFFFF_FFFF {
            return Err(Error::parse("zip64 npz is not supported"));
        }

        let mut entries = HashMap::with_capacity(total);
        let mut cursor = directory_offset;
        for _ in 0..total {
            if read_u32(data, cursor)? != CENTRAL_SIG {
                return Err(Error::parse("invalid zip central directory"));
            }
            let method = read_u16(data, cursor + 10)?;
            let compressed_size = read_u32(data, cursor + 20)? as usize;
            let uncompressed_size = read_u32(data, cursor + 24)? as usize;
            let name_len = read_u16(data, cursor + 28)? as usize;
            let extra_len = read_u16(data, cursor + 30)? as usize;
            let comment_len = read_u16(data, cursor + 32)? as usize;
            let local_offset = read_u32(data, cursor + 42)? as usize;

            let name_bytes = data
                .get(cursor + 46..cursor + 46 + name_len)
                .ok_or_else(|| Error::parse("truncated zip name"))?;
            let raw_name = String::from_utf8_lossy(name_bytes);
            let key = raw_name
                .strip_suffix(".npy")
                .unwrap_or(&raw_name)
                .to_string();

            entries.insert(
                key,
                Entry {
                    method,
                    compressed_size,
                    uncompressed_size,
                    local_offset,
                },
            );
            cursor += 46 + name_len + extra_len + comment_len;
        }

        Ok(Self { data, entries })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Read an array by name as flat `f64` values plus its shape.
    pub fn read_f64(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>)> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| Error::invalid(format!("npz is missing array: {name}")))?;

        let local = entry.local_offset;
        if read_u32(self.data, local)? != LOCAL_SIG {
            return Err(Error::parse(format!("invalid zip local header for {name}")));
        }
        let name_len = read_u16(self.data, local + 26)? as usize;
        let extra_len = read_u16(self.data, local + 28)? as usize;
        let data_start = local + 30 + name_len + extra_len;
        let data_end = data_start
            .checked_add(entry.compressed_size)
            .ok_or_else(|| Error::parse("zip entry size overflow"))?;
        let compressed = self
            .data
            .get(data_start..data_end)
            .ok_or_else(|| Error::parse(format!("truncated zip entry for {name}")))?;

        let raw: Vec<u8> = match entry.method {
            0 => compressed.to_vec(),
            8 => miniz_oxide::inflate::decompress_to_vec(compressed)
                .map_err(|e| Error::parse(format!("deflate {name}: {e}")))?,
            method => {
                return Err(Error::parse(format!(
                    "unsupported zip compression method {method} for {name}"
                )))
            }
        };
        if entry.uncompressed_size != 0 && raw.len() != entry.uncompressed_size {
            return Err(Error::parse(format!(
                "{name}: uncompressed size mismatch ({} != {})",
                raw.len(),
                entry.uncompressed_size
            )));
        }

        parse_npy(&raw, name)
    }
}

struct Dtype {
    little_endian: bool,
    kind: u8,
    size: usize,
}

fn quoted_value<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let key_pos = header.find(key)?;
    let rest = &header[key_pos + key.len()..];
    let colon = rest.find(':')?;
    let after_colon = &rest[colon + 1..];
    let first_quote = after_colon.find(['\'', '"'])?;
    let quote = after_colon.as_bytes()[first_quote] as char;
    let inner = &after_colon[first_quote + 1..];
    let end = inner.find(quote)?;
    Some(&inner[..end])
}

fn parse_descr(header: &str) -> Result<Dtype> {
    let descr =
        quoted_value(header, "descr").ok_or_else(|| Error::parse("npy header has no descr"))?;
    let bytes = descr.as_bytes();
    if bytes.len() < 3 {
        return Err(Error::parse(format!("unsupported npy dtype '{descr}'")));
    }
    let order = bytes[0];
    let kind = bytes[1];
    let size: usize = descr[2..]
        .parse()
        .map_err(|_| Error::parse(format!("unsupported npy dtype '{descr}'")))?;
    Ok(Dtype {
        little_endian: order != b'>',
        kind,
        size,
    })
}

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let key_pos = header
        .find("shape")
        .ok_or_else(|| Error::parse("npy header has no shape"))?;
    let rest = &header[key_pos + 5..];
    let open = rest
        .find('(')
        .ok_or_else(|| Error::parse("npy shape is malformed"))?;
    let close = rest[open..]
        .find(')')
        .ok_or_else(|| Error::parse("npy shape is malformed"))?
        + open;
    let mut shape = Vec::new();
    for part in rest[open + 1..close].split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        shape.push(
            part.parse::<usize>()
                .map_err(|_| Error::parse("npy shape is malformed"))?,
        );
    }
    Ok(shape)
}

fn parse_npy(raw: &[u8], name: &str) -> Result<(Vec<usize>, Vec<f64>)> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        return Err(Error::parse(format!("{name} is not a .npy array")));
    }
    let major = raw[6];
    let (header_len, header_start): (usize, usize) = match major {
        1 => (read_u16(raw, 8)? as usize, 10),
        2 | 3 => (read_u32(raw, 8)? as usize, 12),
        _ => {
            return Err(Error::parse(format!(
                "{name}: unsupported npy version {major}"
            )))
        }
    };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| Error::parse("npy header length overflow"))?;
    let header_bytes = raw
        .get(header_start..header_end)
        .ok_or_else(|| Error::parse(format!("{name}: truncated npy header")))?;
    let header = std::str::from_utf8(header_bytes)
        .map_err(|_| Error::parse(format!("{name}: npy header is not UTF-8")))?;

    if header
        .find("fortran_order")
        .is_some_and(|index| header[index..].contains("True"))
    {
        return Err(Error::parse(format!(
            "{name}: Fortran-ordered arrays are not supported"
        )));
    }

    let dtype = parse_descr(header)?;
    let shape = parse_shape(header)?;
    let count = shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::parse("npy shape is too large"))
    })?;
    let byte_count = count
        .checked_mul(dtype.size)
        .ok_or_else(|| Error::parse("npy array is too large"))?;
    let data = raw
        .get(header_end..header_end + byte_count)
        .ok_or_else(|| Error::parse(format!("{name}: truncated npy data")))?;

    Ok((shape, convert_to_f64(data, &dtype, name)?))
}

fn convert_to_f64(data: &[u8], dtype: &Dtype, name: &str) -> Result<Vec<f64>> {
    macro_rules! convert {
        ($ty:ty, $size:expr) => {{
            let mut out = Vec::with_capacity(data.len() / $size);
            for chunk in data.chunks_exact($size) {
                let mut bytes = [0u8; $size];
                bytes.copy_from_slice(chunk);
                let value = if dtype.little_endian {
                    <$ty>::from_le_bytes(bytes)
                } else {
                    <$ty>::from_be_bytes(bytes)
                };
                out.push(value as f64);
            }
            out
        }};
    }

    let values = match (dtype.kind, dtype.size) {
        (b'f', 8) => convert!(f64, 8),
        (b'f', 4) => convert!(f32, 4),
        (b'i', 8) => convert!(i64, 8),
        (b'i', 4) => convert!(i32, 4),
        (b'i', 1) => convert!(i8, 1),
        (b'u', 8) => convert!(u64, 8),
        (b'u', 4) => convert!(u32, 4),
        (b'u', 1) => convert!(u8, 1),
        (b'b', 1) => convert!(u8, 1),
        _ => {
            return Err(Error::parse(format!(
                "{name}: unsupported npy dtype kind '{}' size {}",
                dtype.kind as char, dtype.size
            )))
        }
    };
    Ok(values)
}
