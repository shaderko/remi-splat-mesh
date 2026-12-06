//! Remi native `REMIGAUS` container.
//!
//! This is what Remi names a `.splat` export. Layout (little-endian):
//!
//! ```text
//! 0..8    b"REMIGAUS"
//! 8..12   u32 schema/version (1)
//! 12..16  u32 splat count (1..=262144)
//! 16..    count * 14 * f32
//! ```
//!
//! Each record is 14 floats: positions (3), activated scales (3), unit WXYZ
//! rotations (4), linear opacity (1), SH DC (3). Positions and rotations use
//! the exported PLY Z-up frame.

use crate::error::{Error, Result};
use crate::types::Splats;

pub const MAGIC: &[u8; 8] = b"REMIGAUS";
pub const SCHEMA: u32 = 1;
pub const MAX_SPLATS: u32 = 262_144;
const HEADER_BYTES: usize = 16;
const RECORD_FLOATS: usize = 14;
const RECORD_BYTES: usize = RECORD_FLOATS * 4;

pub fn is_remigaus(data: &[u8]) -> bool {
    data.len() >= MAGIC.len() && &data[..MAGIC.len()] == MAGIC
}

#[inline]
fn f32_at(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Decode a native Remi `REMIGAUS` archive into splat parameters.
pub fn load_remigaus(data: &[u8]) -> Result<Splats> {
    if data.len() < HEADER_BYTES {
        return Err(Error::parse("incomplete REMIGAUS header"));
    }
    if !is_remigaus(data) {
        return Err(Error::parse("not a REMIGAUS file"));
    }

    let version = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
    let count = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
    if version != SCHEMA {
        return Err(Error::parse(format!(
            "unsupported REMIGAUS schema {version}"
        )));
    }
    if count == 0 || count > MAX_SPLATS {
        return Err(Error::parse(format!(
            "unsupported REMIGAUS splat count {count}"
        )));
    }

    let count = count as usize;
    let expected = HEADER_BYTES
        .checked_add(
            count
                .checked_mul(RECORD_BYTES)
                .ok_or_else(|| Error::parse("REMIGAUS payload size overflow"))?,
        )
        .ok_or_else(|| Error::parse("REMIGAUS payload size overflow"))?;
    if data.len() != expected {
        return Err(Error::parse(format!(
            "REMIGAUS byte length {} does not match count {count} (expected {expected})",
            data.len()
        )));
    }

    let mut positions = Vec::with_capacity(count);
    let mut scales = Vec::with_capacity(count);
    let mut rotations = Vec::with_capacity(count);
    let mut opacities = Vec::with_capacity(count);
    let mut colors = Vec::with_capacity(count);

    for (index, record) in data[HEADER_BYTES..].chunks_exact(RECORD_BYTES).enumerate() {
        let f = |k: usize| f32_at(record, k * 4) as f64;

        let position = [f(0), f(1), f(2)];
        let scale = [f(3), f(4), f(5)];
        let rotation = [f(6), f(7), f(8), f(9)];
        let opacity = f(10);
        let color = [f(11), f(12), f(13)];

        if !position
            .iter()
            .chain(scale.iter())
            .chain(rotation.iter())
            .all(|v| v.is_finite())
            || !opacity.is_finite()
            || !color.iter().all(|v| v.is_finite())
        {
            return Err(Error::parse(format!(
                "REMIGAUS splat {index} has non-finite values"
            )));
        }
        if scale.iter().any(|&v| v <= 0.0) {
            return Err(Error::parse(format!(
                "REMIGAUS splat {index} has a non-positive scale"
            )));
        }
        if !(0.0..=1.0).contains(&opacity) {
            return Err(Error::parse(format!(
                "REMIGAUS splat {index} has opacity outside [0, 1]"
            )));
        }
        let norm = (rotation[0] * rotation[0]
            + rotation[1] * rotation[1]
            + rotation[2] * rotation[2]
            + rotation[3] * rotation[3])
            .sqrt();
        if (norm - 1.0).abs() > 1e-3 {
            return Err(Error::parse(format!(
                "REMIGAUS splat {index} rotation is not a unit quaternion"
            )));
        }

        positions.push(position);
        scales.push(scale);
        rotations.push(rotation);
        opacities.push(opacity);
        colors.push(color);
    }

    Splats::new(positions, scales, rotations, opacities, Some(colors))
}

/// Build a minimal `REMIGAUS` buffer. Useful for tests and tools.
pub fn write_remigaus(splats: &Splats) -> Vec<u8> {
    let count = splats.len();
    let mut out = Vec::with_capacity(HEADER_BYTES + count * RECORD_BYTES);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&SCHEMA.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for i in 0..count {
        let mut push = |value: f64| out.extend_from_slice(&(value as f32).to_le_bytes());
        for v in splats.positions[i] {
            push(v);
        }
        for v in splats.scales[i] {
            push(v);
        }
        for v in splats.rotations[i] {
            push(v);
        }
        push(splats.opacities[i]);
        match &splats.colors {
            Some(colors) => {
                for v in colors[i] {
                    push(v);
                }
            }
            None => {
                for _ in 0..3 {
                    push(0.0);
                }
            }
        }
    }
    out
}
