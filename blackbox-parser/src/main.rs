use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use clap::Parser as CliParser;
use anyhow::{Result, anyhow, Context};
use rusqlite::{Connection, params_from_iter, types::Value};

#[derive(CliParser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(short, long, help = "Input Betaflight/INAV BBL log file")]
    input: PathBuf,

    #[arg(short, long, help = "Output SQLite database (.db/.sqlite) or CSV file (.csv)")]
    output: PathBuf,
}


#[derive(Debug, Clone)]
struct FrameFieldDef {
    name: String,
    #[allow(dead_code)]
    signed: bool,
    predictor: u8,
    encoding: u8,
}

#[derive(Debug, Default)]
struct BBLHeader {
    properties: HashMap<String, String>,
    i_field_defs: Vec<FrameFieldDef>,
    p_field_defs: Vec<FrameFieldDef>,
    s_field_defs: Vec<FrameFieldDef>,
    // Performance Caches
    pub cached_minthrottle: i64,
    pub cached_motor_0_output: i64,
}

struct BBLReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BBLReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn has_data(&self) -> bool {
        self.pos < self.data.len()
    }

    fn read_byte(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(anyhow!("Unexpected end of data"));
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn peek_byte(&self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(anyhow!("Unexpected end of data"));
        }
        Ok(self.data[self.pos])
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(anyhow!("Unexpected end of data"));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_line(&mut self) -> Option<String> {
        let start = self.pos;
        while self.pos < self.data.len() {
            if self.data[self.pos] == 0x0A {
                let end = self.pos;
                self.pos += 1;
                let line_bytes = &self.data[start..end];
                let line = String::from_utf8_lossy(line_bytes).into_owned();
                return Some(line.trim_end_matches('\r').to_string());
            }
            self.pos += 1;
        }
        if self.pos > start {
            let line_bytes = &self.data[start..self.pos];
            let line = String::from_utf8_lossy(line_bytes).into_owned();
            return Some(line.trim_end_matches('\r').to_string());
        }
        None
    }

    fn skip_to_frame(&mut self) -> Option<u8> {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == b'I' || b == b'P' || b == b'S' || b == b'E' || b == b'H' {
                return Some(b);
            }
            self.pos += 1;
        }
        None
    }

    fn read_unsigned_vb(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0;
        for _ in 0..5 {
            let b = self.read_byte()?;
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Ok(result)
    }

    fn read_signed_vb(&mut self) -> Result<i64> {
        let raw = self.read_unsigned_vb()?;
        Ok(((raw >> 1) as i64) ^ -((raw & 1) as i64))
    }

    fn read_neg_14bit(&mut self) -> Result<i64> {
        let mut raw = self.read_unsigned_vb()?;
        if (raw & 0x2000) != 0 {
            raw |= 0xFFFF_FFFF_FFFF_C000u64;
        }
        Ok(-(raw as i64))
    }

    fn read_tag2_3s32(&mut self) -> Result<Vec<i64>> {
        let header = self.read_byte()?;
        let tag = (header >> 6) & 0x03;
        match tag {
            0 => {
                let mut val0 = ((header >> 4) & 0x03) as i64;
                let mut val1 = ((header >> 2) & 0x03) as i64;
                let mut val2 = (header & 0x03) as i64;
                if val0 >= 2 { val0 -= 4; }
                if val1 >= 2 { val1 -= 4; }
                if val2 >= 2 { val2 -= 4; }
                Ok(vec![val0, val1, val2])
            }
            1 => {
                let mut val0 = (header & 0x0F) as i64;
                let byte2 = self.read_byte()?;
                let mut val1 = ((byte2 >> 4) & 0x0F) as i64;
                let mut val2 = (byte2 & 0x0F) as i64;
                if val0 >= 8 { val0 -= 16; }
                if val1 >= 8 { val1 -= 16; }
                if val2 >= 8 { val2 -= 16; }
                Ok(vec![val0, val1, val2])
            }
            2 => {
                let mut val0 = (header & 0x3F) as i64;
                if val0 >= 32 { val0 -= 64; }
                let byte2 = self.read_byte()?;
                let val1 = if byte2 < 128 { byte2 as i64 } else { byte2 as i64 - 256 };
                let byte3 = self.read_byte()?;
                let val2 = if byte3 < 128 { byte3 as i64 } else { byte3 as i64 - 256 };
                Ok(vec![val0, val1, val2])
            }
            _ => {
                let mut selector2 = header & 0x3F;
                let mut values = Vec::with_capacity(3);
                for _ in 0..3 {
                    let field_width = selector2 & 0x03;
                    selector2 >>= 2;
                    let val = match field_width {
                        0 => {
                            let b = self.read_byte()?;
                            if b < 128 { b as i64 } else { b as i64 - 256 }
                        }
                        1 => {
                            let lo = self.read_byte()?;
                            let hi = self.read_byte()?;
                            let mut val = (lo as u32 | ((hi as u32) << 8)) as i64;
                            if val >= 0x8000 { val -= 0x10000; }
                            val
                        }
                        2 => {
                            let b0 = self.read_byte()?;
                            let b1 = self.read_byte()?;
                            let b2 = self.read_byte()?;
                            let mut val = (b0 as u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16)) as i64;
                            if val >= 0x800000 { val -= 0x1000000; }
                            val
                        }
                        _ => {
                            let b0 = self.read_byte()?;
                            let b1 = self.read_byte()?;
                            let b2 = self.read_byte()?;
                            let b3 = self.read_byte()?;
                            let mut val = (b0 as u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24)) as i64;
                            if val >= 0x80000000 { val -= 0x100000000; }
                            val
                        }
                    };
                    values.push(val);
                }
                Ok(values)
            }
        }
    }

    fn read_tag8_4s16(&mut self) -> Result<Vec<i64>> {
        let tag = self.read_byte()?;
        let mut values = vec![0i64; 4];
        let mut nibble_buffer = 0u8;
        let mut nibble_index = 0;

        for i in 0..4 {
            let field_tag = (tag >> (i * 2)) & 0x03;
            match field_tag {
                0 => {
                    values[i] = 0;
                }
                1 => {
                    let raw_nibble = if nibble_index == 0 {
                        nibble_buffer = self.read_byte()?;
                        nibble_index = 1;
                        nibble_buffer & 0x0F
                    } else {
                        nibble_index = 0;
                        (nibble_buffer >> 4) & 0x0F
                    };
                    let mut val = raw_nibble as i64;
                    if val >= 8 {
                        val -= 16;
                    }
                    values[i] = val;
                }
                2 => {
                    let raw = self.read_byte()?;
                    values[i] = if raw >= 128 { raw as i64 - 256 } else { raw as i64 };
                }
                _ => {
                    let lo = self.read_byte()?;
                    let hi = self.read_byte()?;
                    let mut val = (lo as u32 | ((hi as u32) << 8)) as i64;
                    if val >= 0x8000 {
                        val -= 0x10000;
                    }
                    values[i] = val;
                }
            }
        }
        Ok(values)
    }

    fn read_tag8_8svb(&mut self, count: usize) -> Result<Vec<i64>> {
        let tag = self.read_byte()?;
        let mut values = Vec::with_capacity(count);
        let limit = count.min(8);
        for i in 0..limit {
            if (tag & (1 << i)) != 0 {
                values.push(self.read_signed_vb()?);
            } else {
                values.push(0);
            }
        }
        if count > 8 {
            for _ in 8..count {
                values.push(self.read_signed_vb()?);
            }
        }
        Ok(values)
    }

    fn read_tag2_3svariable(&mut self) -> Result<Vec<i64>> {
        let header = self.read_byte()?;
        let tag = (header >> 6) & 0x03;
        match tag {
            0 => {
                let mut val0 = ((header >> 4) & 0x03) as i64;
                let mut val1 = ((header >> 2) & 0x03) as i64;
                let mut val2 = (header & 0x03) as i64;
                if val0 >= 2 { val0 -= 4; }
                if val1 >= 2 { val1 -= 4; }
                if val2 >= 2 { val2 -= 4; }
                Ok(vec![val0, val1, val2])
            }
            1 => {
                let byte2 = self.read_byte()?;
                let mut val0 = ((header >> 1) & 0x1F) as i64;
                let mut val1 = (((header & 0x01) << 4) | ((byte2 >> 4) & 0x0F)) as i64;
                let mut val2 = (byte2 & 0x0F) as i64;
                if val0 >= 16 { val0 -= 32; }
                if val1 >= 16 { val1 -= 32; }
                if val2 >= 8 { val2 -= 16; }
                Ok(vec![val0, val1, val2])
            }
            2 => {
                let byte2 = self.read_byte()?;
                let byte3 = self.read_byte()?;
                let mut val0 = (((header & 0x3F) as u16) << 2 | ((byte2 >> 6) & 0x03) as u16) as i64;
                let mut val1 = (((byte2 & 0x3F) as u16) << 1 | ((byte3 >> 7) & 0x01) as u16) as i64;
                let mut val2 = (byte3 & 0x7F) as i64;
                if val0 >= 128 { val0 -= 256; }
                if val1 >= 64 { val1 -= 128; }
                if val2 >= 64 { val2 -= 128; }
                Ok(vec![val0, val1, val2])
            }
            _ => {
                let mut selector2 = header & 0x3F;
                let mut values = Vec::with_capacity(3);
                for _ in 0..3 {
                    let field_width = selector2 & 0x03;
                    selector2 >>= 2;
                    let val = match field_width {
                        0 => {
                            let b = self.read_byte()?;
                            if b < 128 { b as i64 } else { b as i64 - 256 }
                        }
                        1 => {
                            let lo = self.read_byte()?;
                            let hi = self.read_byte()?;
                            let mut val = (lo as u32 | ((hi as u32) << 8)) as i64;
                            if val >= 0x8000 { val -= 0x10000; }
                            val
                        }
                        2 => {
                            let b0 = self.read_byte()?;
                            let b1 = self.read_byte()?;
                            let b2 = self.read_byte()?;
                            let mut val = (b0 as u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16)) as i64;
                            if val >= 0x800000 { val -= 0x1000000; }
                            val
                        }
                        _ => {
                            let b0 = self.read_byte()?;
                            let b1 = self.read_byte()?;
                            let b2 = self.read_byte()?;
                            let b3 = self.read_byte()?;
                            let mut val = (b0 as u32 | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24)) as i64;
                            if val >= 0x80000000 { val -= 0x100000000; }
                            val
                        }
                    };
                    values.push(val);
                }
                Ok(values)
            }
        }
    }
}

fn parse_int_list(s: &str) -> Vec<i64> {
    s.split(',')
        .map(|p| p.trim().parse::<i64>().unwrap_or(0))
        .collect()
}

fn apply_predictor(
    predictor: u8,
    raw_value: i64,
    prev_values: &[i64],
    field_idx: usize,
    all_prev: &[i64],
    header: &BBLHeader,
    prev_prev_values: Option<&[i64]>,
    motor_0_idx: Option<usize>,
    loop_iteration_idx: Option<usize>,
) -> i64 {
    match predictor {
        0 => raw_value,
        1 => raw_value + prev_values.get(field_idx).copied().unwrap_or(0),
        2 => {
            let prev = prev_values.get(field_idx).copied().unwrap_or(0);
            if let Some(pp_vals) = prev_prev_values {
                let prev_prev = pp_vals.get(field_idx).copied().unwrap_or(prev);
                raw_value + 2 * prev - prev_prev
            } else {
                raw_value + prev
            }
        }
        3 => {
            let prev = prev_values.get(field_idx).copied().unwrap_or(0);
            if let Some(pp_vals) = prev_prev_values {
                let prev_prev = pp_vals.get(field_idx).copied().unwrap_or(prev);
                raw_value + (prev + prev_prev) / 2
            } else {
                raw_value + prev
            }
        }
        4 => raw_value + header.cached_minthrottle,
        5 => {
            let motor_0_val = motor_0_idx
                .and_then(|idx| all_prev.get(idx).copied())
                .unwrap_or(0);
            raw_value + motor_0_val
        }
        6 => {
            prev_values.get(field_idx).copied().unwrap_or(0) + 1 + raw_value
        }
        8 => raw_value + 1500,
        9 => {
            let vbatref = header.properties.get("vbatref")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0);
            raw_value + vbatref
        }
        10 => {
            let time_val = loop_iteration_idx
                .and_then(|idx| prev_values.get(idx).copied())
                .unwrap_or(0);
            raw_value + time_val
        }
        11 => raw_value + header.cached_motor_0_output,
        _ => raw_value,
    }
}

fn decode_i_frame(
    reader: &mut BBLReader,
    header: &BBLHeader,
    prev_values: &[i64],
    prev_prev_values: &[i64],
    motor_0_idx: Option<usize>,
    loop_iteration_idx: Option<usize>,
) -> Result<Vec<i64>> {
    let mut values = vec![0i64; header.i_field_defs.len()];
    let mut i = 0;
    while i < header.i_field_defs.len() {
        let fdef = &header.i_field_defs[i];
        let encoding = fdef.encoding;

        if encoding == 7 || encoding == 10 {
            let raw_values = if encoding == 7 {
                reader.read_tag2_3s32()?
            } else {
                reader.read_tag2_3svariable()?
            };
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.i_field_defs.len() {
                    let fd = &header.i_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_values, i + j, &values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += raw_values.len();
        } else if encoding == 8 {
            let raw_values = reader.read_tag8_4s16()?;
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.i_field_defs.len() {
                    let fd = &header.i_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_values, i + j, &values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += raw_values.len();
        } else if encoding == 6 {
            let mut count = 0;
            while i + count < header.i_field_defs.len() && header.i_field_defs[i + count].encoding == 6 {
                count += 1;
            }
            let raw_values = reader.read_tag8_8svb(count)?;
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.i_field_defs.len() {
                    let fd = &header.i_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_values, i + j, &values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += count;
        } else {
            let rv = match encoding {
                0 => reader.read_signed_vb()?,
                1 => reader.read_unsigned_vb()? as i64,
                3 => reader.read_neg_14bit()?,
                9 => 0,
                10 => reader.read_signed_vb()?,
                _ => reader.read_signed_vb()?,
            };
            values[i] = apply_predictor(
                fdef.predictor, rv, prev_values, i, &values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
            );
            i += 1;
        }
    }
    Ok(values)
}

fn decode_p_frame(
    reader: &mut BBLReader,
    header: &BBLHeader,
    prev_values: &[i64],
    prev_prev_values: &[i64],
    motor_0_idx: Option<usize>,
    loop_iteration_idx: Option<usize>,
) -> Result<Vec<i64>> {
    let mut values = vec![0i64; header.p_field_defs.len()];
    let mut i = 0;
    while i < header.p_field_defs.len() {
        let fdef = &header.p_field_defs[i];
        let encoding = fdef.encoding;

        if encoding == 7 || encoding == 10 {
            let raw_values = if encoding == 7 {
                reader.read_tag2_3s32()?
            } else {
                reader.read_tag2_3svariable()?
            };
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.p_field_defs.len() {
                    let fd = &header.p_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_values, i + j, prev_values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += raw_values.len();
        } else if encoding == 8 {
            let raw_values = reader.read_tag8_4s16()?;
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.p_field_defs.len() {
                    let fd = &header.p_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_values, i + j, prev_values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += raw_values.len();
        } else if encoding == 6 {
            let mut count = 0;
            while i + count < header.p_field_defs.len() && header.p_field_defs[i + count].encoding == 6 {
                count += 1;
            }
            let raw_values = reader.read_tag8_8svb(count)?;
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.p_field_defs.len() {
                    let fd = &header.p_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_values, i + j, prev_values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += count;
        } else {
            let rv = match encoding {
                0 => reader.read_signed_vb()?,
                1 => reader.read_unsigned_vb()? as i64,
                3 => reader.read_neg_14bit()?,
                9 => 0,
                10 => reader.read_signed_vb()?,
                _ => reader.read_signed_vb()?,
            };
            values[i] = apply_predictor(
                fdef.predictor, rv, prev_values, i, prev_values, header, Some(prev_prev_values), motor_0_idx, loop_iteration_idx
            );
            i += 1;
        }
    }
    Ok(values)
}

fn decode_s_frame(
    reader: &mut BBLReader,
    header: &BBLHeader,
    prev_slow: &[i64],
    motor_0_idx: Option<usize>,
    loop_iteration_idx: Option<usize>,
) -> Result<Vec<i64>> {
    let mut values = vec![0i64; header.s_field_defs.len()];
    let mut i = 0;
    while i < header.s_field_defs.len() {
        let fdef = &header.s_field_defs[i];
        let encoding = fdef.encoding;

        if encoding == 7 || encoding == 10 {
            let raw_values = if encoding == 7 {
                reader.read_tag2_3s32()?
            } else {
                reader.read_tag2_3svariable()?
            };
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.s_field_defs.len() {
                    let fd = &header.s_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_slow, i + j, prev_slow, header, None, motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += raw_values.len();
        } else if encoding == 8 {
            let raw_values = reader.read_tag8_4s16()?;
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.s_field_defs.len() {
                    let fd = &header.s_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_slow, i + j, prev_slow, header, None, motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += raw_values.len();
        } else if encoding == 6 {
            let mut count = 0;
            while i + count < header.s_field_defs.len() && header.s_field_defs[i + count].encoding == 6 {
                count += 1;
            }
            let raw_values = reader.read_tag8_8svb(count)?;
            for (j, &rv) in raw_values.iter().enumerate() {
                if i + j < header.s_field_defs.len() {
                    let fd = &header.s_field_defs[i + j];
                    values[i + j] = apply_predictor(
                        fd.predictor, rv, prev_slow, i + j, prev_slow, header, None, motor_0_idx, loop_iteration_idx
                    );
                }
            }
            i += count;
        } else {
            let rv = match encoding {
                0 => reader.read_signed_vb()?,
                1 => reader.read_unsigned_vb()? as i64,
                3 => reader.read_neg_14bit()?,
                9 => 0,
                10 => reader.read_signed_vb()?,
                _ => reader.read_signed_vb()?,
            };
            values[i] = apply_predictor(
                fdef.predictor, rv, prev_slow, i, prev_slow, header, None, motor_0_idx, loop_iteration_idx
            );
            i += 1;
        }
    }
    Ok(values)
}

fn decode_e_frame(reader: &mut BBLReader) -> Result<()> {
    let event_type = reader.read_unsigned_vb()?;
    match event_type {
        0 => {
            let _time = reader.read_unsigned_vb()?;
        }
        13 => {
            let adj_func = reader.read_unsigned_vb()?;
            if adj_func > 127 {
                let _float_bytes = reader.read_bytes(4)?;
            } else {
                let _val = reader.read_signed_vb()?;
            }
        }
        14 => {
            let _iteration = reader.read_unsigned_vb()?;
            let _time = reader.read_unsigned_vb()?;
        }
        15 => {
            // Betaflight Disarm Event: consume the reason code (unsigned_vb)
            let _disarm_reason = reader.read_unsigned_vb()?;
        }
        30 => {
            let _flags = reader.read_unsigned_vb()?;
            let _last_flags = reader.read_unsigned_vb()?;
        }
        40 => {
            // INAV IMU Failure: consume the errorCode (unsigned_vb)
            let _error_code = reader.read_unsigned_vb()?;
        }
        255 => {
            // End of log marker
        }
        _ => {}
    }
    Ok(())
}

fn parse_header(reader: &mut BBLReader) -> Result<BBLHeader> {
    let mut header = BBLHeader::default();

    let mut i_field_names = Vec::new();
    let mut i_field_signed = Vec::new();
    let mut i_field_predictor = Vec::new();
    let mut i_field_encoding = Vec::new();

    let mut p_field_predictor = Vec::new();
    let mut p_field_encoding = Vec::new();

    let mut s_field_names = Vec::new();
    let mut s_field_signed = Vec::new();
    let mut s_field_predictor = Vec::new();
    let mut s_field_encoding = Vec::new();

    while reader.has_data() {
        if reader.peek_byte()? != b'H' {
            break;
        }

        let line = match reader.read_line() {
            Some(l) => l,
            None => break,
        };

        if !line.starts_with("H ") {
            continue;
        }

        let content = &line[2..];
        if let Some((key, value)) = content.split_once(':') {
            let key = key.trim().to_string();
            let value = value.trim().to_string();
            header.properties.insert(key.clone(), value.clone());

            match key.as_str() {
                "Field I name" => i_field_names = value.split(',').map(|s| s.trim().to_string()).collect(),
                "Field I signed" => i_field_signed = parse_int_list(&value),
                "Field I predictor" => i_field_predictor = parse_int_list(&value),
                "Field I encoding" => i_field_encoding = parse_int_list(&value),
                "Field P predictor" => p_field_predictor = parse_int_list(&value),
                "Field P encoding" => p_field_encoding = parse_int_list(&value),
                "Field S name" => s_field_names = value.split(',').map(|s| s.trim().to_string()).collect(),
                "Field S signed" => s_field_signed = parse_int_list(&value),
                "Field S predictor" => s_field_predictor = parse_int_list(&value),
                "Field S encoding" => s_field_encoding = parse_int_list(&value),
                _ => {}
            }
        }
    }

    header.i_field_defs = i_field_names.iter().enumerate().map(|(i, name)| {
        FrameFieldDef {
            name: name.clone(),
            signed: i_field_signed.get(i).copied().unwrap_or(0) != 0,
            predictor: i_field_predictor.get(i).copied().unwrap_or(0) as u8,
            encoding: i_field_encoding.get(i).copied().unwrap_or(0) as u8,
        }
    }).collect();

    header.p_field_defs = i_field_names.iter().enumerate().map(|(i, name)| {
        FrameFieldDef {
            name: name.clone(),
            signed: i_field_signed.get(i).copied().unwrap_or(0) != 0,
            predictor: p_field_predictor.get(i).copied().unwrap_or(0) as u8,
            encoding: p_field_encoding.get(i).copied().unwrap_or(0) as u8,
        }
    }).collect();

    header.s_field_defs = s_field_names.iter().enumerate().map(|(i, name)| {
        FrameFieldDef {
            name: name.clone(),
            signed: s_field_signed.get(i).copied().unwrap_or(0) != 0,
            predictor: s_field_predictor.get(i).copied().unwrap_or(0) as u8,
            encoding: s_field_encoding.get(i).copied().unwrap_or(0) as u8,
        }
    }).collect();

    // Cache static settings on the header to optimize hot-path predictor execution
    let minthrottle = header.properties.get("minthrottle")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(1070);
    header.cached_minthrottle = minthrottle;

    let motor_output_raw = header.properties.get("motorOutput");
    header.cached_motor_0_output = match motor_output_raw {
        Some(s) if s.contains(',') => {
            s.split(',')
                .next()
                .and_then(|v| v.parse::<i64>().ok())
                .unwrap_or(minthrottle)
        }
        _ => minthrottle,
    };

    Ok(header)
}

fn has_corrupted_imu_values(values: &[i64], header: &BBLHeader) -> bool {
    for (i, def) in header.i_field_defs.iter().enumerate() {
        if def.name.starts_with("accSmooth") || def.name.starts_with("accData") {
            if let Some(&val) = values.get(i) {
                if val.abs() > 32768 {
                    return true;
                }
            }
        } else if def.name.starts_with("gyroADC") {
            if let Some(&val) = values.get(i) {
                if val.abs() > 32768 {
                    return true;
                }
            }
        }
    }
    false
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("Reading log file: {:?}", args.input);
    let data = std::fs::read(&args.input)
        .with_context(|| format!("Failed to read input file: {:?}", args.input))?;

    let mut reader = BBLReader::new(&data);

    let is_sqlite = args.output.extension()
        .map_or(false, |ext| ext == "db" || ext == "sqlite");

    let mut conn = if is_sqlite {
        println!("Writing parsed data to SQLite DB: {:?}", args.output);
        let conn = Connection::open(&args.output)
            .with_context(|| format!("Failed to open SQLite database: {:?}", args.output))?;
        Some(conn)
    } else {
        None
    };

    let mut csv_writer = if !is_sqlite {
        println!("Writing parsed data to CSV: {:?}", args.output);
        let file = File::create(&args.output)
            .with_context(|| format!("Failed to create output file: {:?}", args.output))?;
        Some(csv::Writer::from_writer(file))
    } else {
        None
    };

    if let Some(ref mut c) = conn {
        c.execute(
            "CREATE TABLE IF NOT EXISTS headers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT,
                segment_index INTEGER,
                raw_headers_json TEXT
            )",
            [],
        )?;
        c.execute(
            "CREATE TABLE IF NOT EXISTS log_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                segment_id INTEGER,
                frame_type TEXT
            )",
            [],
        )?;
    }

    let mut is_first_segment = true;
    let mut motor_0_idx = None;
    let mut loop_iteration_idx = None;
    let mut segment_index = 0;

    let mut frame_count = 0;
    let mut i_frame_count = 0;
    let mut p_frame_count = 0;
    let mut s_frame_count = 0;
    let mut e_frame_count = 0;

    while reader.has_data() {
        let mut found = false;
        let magic = b"H Product:";
        while reader.pos + magic.len() <= reader.data.len() {
            if &reader.data[reader.pos..reader.pos + magic.len()] == magic {
                found = true;
                break;
            }
            reader.pos += 1;
        }

        if !found {
            break;
        }

        let header = parse_header(&mut reader)?;
        println!("Parsed segment header with {} I-fields and {} S-fields", header.i_field_defs.len(), header.s_field_defs.len());

        let segment_id = if let Some(ref mut c) = conn {
            let file_name = args.input.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
            let raw_headers_json = serde_json::to_string(&header.properties)
                .with_context(|| "Failed to serialize header properties to JSON")?;
            
            c.execute(
                "INSERT INTO headers (file_name, segment_index, raw_headers_json) VALUES (?1, ?2, ?3)",
                (&file_name, segment_index, &raw_headers_json),
            )?;
            c.last_insert_rowid()
        } else {
            0
        };

        // Schema sync for log_data dynamic columns
        if let Some(ref mut c) = conn {
            let mut existing_cols = std::collections::HashSet::new();
            let mut stmt = c.prepare("PRAGMA table_info(log_data)")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let col_name: String = row.get(1)?;
                existing_cols.insert(col_name);
            }

            for fdef in &header.i_field_defs {
                if !existing_cols.contains(&fdef.name) {
                    let alter_query = format!("ALTER TABLE log_data ADD COLUMN \"{}\" INTEGER", fdef.name);
                    c.execute(&alter_query, [])?;
                }
            }
        }

        if !is_sqlite && is_first_segment {
            if let Some(ref mut writer) = csv_writer {
                let mut csv_headers = Vec::with_capacity(header.i_field_defs.len() + 1);
                csv_headers.push("frame_type".to_string());
                for fdef in &header.i_field_defs {
                    csv_headers.push(fdef.name.clone());
                }
                writer.write_record(&csv_headers)?;
            }
            is_first_segment = false;
        }

        for (idx, fdef) in header.i_field_defs.iter().enumerate() {
            if fdef.name == "motor[0]" {
                motor_0_idx = Some(idx);
            } else if fdef.name == "loopIteration" {
                loop_iteration_idx = Some(idx);
            }
        }

        let mut prev_values = vec![0i64; header.i_field_defs.len()];
        let mut prev_prev_values = vec![0i64; header.i_field_defs.len()];
        let mut prev_slow = vec![0i64; header.s_field_defs.len()];
        let mut prev_initialized = false;
        let mut corrupt_frame_count = 0;
        let max_corrupt_frames = 5;

        let tx = if let Some(ref mut c) = conn {
            Some(c.transaction()?)
        } else {
            None
        };

        let insert_sql = if is_sqlite {
            let cols_str: Vec<String> = header.i_field_defs.iter().map(|f| format!("\"{}\"", f.name)).collect();
            let placeholders: Vec<String> = (1..=header.i_field_defs.len()).map(|i| format!("?{}", i + 2)).collect();
            format!(
                "INSERT INTO log_data (segment_id, frame_type, {}) VALUES (?1, ?2, {})",
                cols_str.join(", "),
                placeholders.join(", ")
            )
        } else {
            String::new()
        };

        {
            let mut opt_stmt = if let Some(ref transaction) = tx {
                Some(transaction.prepare(&insert_sql)?)
            } else {
                None
            };

            while reader.has_data() {
                if reader.peek_byte()? == b'H' {
                    if reader.pos + 2 < reader.data.len() && reader.data[reader.pos + 1] == b' ' {
                        let save_pos = reader.pos;
                        if let Some(line) = reader.read_line() {
                            if line.contains("Product:") {
                                reader.pos = save_pos;
                                println!("Found next segment starting; switching segment");
                                break;
                            }
                        }
                        continue;
                    }
                }

                let frame_marker = reader.read_byte()?;
                match frame_marker {
                    b'I' => {
                        match decode_i_frame(&mut reader, &header, &prev_values, &prev_prev_values, motor_0_idx, loop_iteration_idx) {
                            Ok(values) => {
                                prev_prev_values = values.clone();
                                prev_values = values.clone();
                                prev_initialized = true;

                                if has_corrupted_imu_values(&values, &header) {
                                    corrupt_frame_count += 1;
                                    if corrupt_frame_count >= max_corrupt_frames {
                                        eprintln!("BBL: {} consecutive corrupted frames at frame {}, stopping segment parse", corrupt_frame_count, frame_count);
                                        break;
                                    }
                                    continue;
                                }
                                corrupt_frame_count = 0;

                                if let Some(ref mut stmt) = opt_stmt {
                                    let mut sql_params = Vec::with_capacity(2 + values.len());
                                    sql_params.push(Value::Integer(segment_id));
                                    sql_params.push(Value::Text("I".to_string()));
                                    for &v in &values {
                                        sql_params.push(Value::Integer(v));
                                    }
                                    stmt.execute(params_from_iter(sql_params))?;
                                } else if let Some(ref mut writer) = csv_writer {
                                    let mut record = Vec::with_capacity(values.len() + 1);
                                    record.push("I".to_string());
                                    for v in &values {
                                        record.push(v.to_string());
                                    }
                                    writer.write_record(&record)?;
                                }

                                frame_count += 1;
                                i_frame_count += 1;
                            }
                            Err(e) => {
                                eprintln!("Error decoding I-frame at pos {}: {}", reader.pos, e);
                                if reader.skip_to_frame().is_none() { break; }
                            }
                        }
                    }
                    b'P' => {
                        if !prev_initialized {
                            if reader.skip_to_frame().is_none() { break; }
                            continue;
                        }
                        match decode_p_frame(&mut reader, &header, &prev_values, &prev_prev_values, motor_0_idx, loop_iteration_idx) {
                            Ok(values) => {
                                prev_prev_values = prev_values.clone();
                                prev_values = values.clone();

                                if let Some(ref mut stmt) = opt_stmt {
                                    let mut sql_params = Vec::with_capacity(2 + values.len());
                                    sql_params.push(Value::Integer(segment_id));
                                    sql_params.push(Value::Text("P".to_string()));
                                    for &v in &values {
                                        sql_params.push(Value::Integer(v));
                                    }
                                    stmt.execute(params_from_iter(sql_params))?;
                                } else if let Some(ref mut writer) = csv_writer {
                                    let mut record = Vec::with_capacity(values.len() + 1);
                                    record.push("P".to_string());
                                    for v in &values {
                                        record.push(v.to_string());
                                    }
                                    writer.write_record(&record)?;
                                }

                                frame_count += 1;
                                p_frame_count += 1;
                            }
                            Err(e) => {
                                eprintln!("Error decoding P-frame at pos {}: {}", reader.pos, e);
                                if reader.skip_to_frame().is_none() { break; }
                            }
                        }
                    }
                    b'S' => {
                        match decode_s_frame(&mut reader, &header, &prev_slow, motor_0_idx, loop_iteration_idx) {
                            Ok(values) => {
                                prev_slow = values;
                                s_frame_count += 1;
                            }
                            Err(e) => {
                                eprintln!("Error decoding S-frame at pos {}: {}", reader.pos, e);
                                if reader.skip_to_frame().is_none() { break; }
                            }
                        }
                    }
                    b'E' => {
                        if let Err(e) = decode_e_frame(&mut reader) {
                            eprintln!("Error decoding E-frame at pos {}: {}", reader.pos, e);
                            if reader.skip_to_frame().is_none() { break; }
                        } else {
                            e_frame_count += 1;
                        }
                    }
                    _ => {
                        if reader.skip_to_frame().is_none() {
                            break;
                        }
                    }
                }
            }
        }

        if let Some(transaction) = tx {
            transaction.commit()?;
        }
        segment_index += 1;
    }

    if let Some(ref mut writer) = csv_writer {
        writer.flush()?;
    }

    println!("Successfully parsed {} frames in total:", frame_count);
    println!("  I-frames: {}", i_frame_count);
    println!("  P-frames: {}", p_frame_count);
    println!("  S-frames: {}", s_frame_count);
    println!("  E-frames: {}", e_frame_count);

    Ok(())
}
