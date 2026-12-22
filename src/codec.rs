//! Bounds-checked binary encoding and CRC-32. Reading never panics on bad input.

use std::io;

pub fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("damaged index data ({what})"))
}

const TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut n = 1;
    while n < 8 {
        let mut i = 0;
        while i < 256 {
            t[n][i] = (t[n - 1][i] >> 8) ^ t[0][(t[n - 1][i] & 255) as usize];
            i += 1;
        }
        n += 1;
    }
    t
};

/// CRC-32 (IEEE), eight bytes at a time.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    let (blocks, rest) = data.as_chunks::<8>();
    for b in blocks {
        let low = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        c = TABLES[7][(low & 255) as usize]
            ^ TABLES[6][(low >> 8 & 255) as usize]
            ^ TABLES[5][(low >> 16 & 255) as usize]
            ^ TABLES[4][(low >> 24) as usize]
            ^ TABLES[3][b[4] as usize]
            ^ TABLES[2][b[5] as usize]
            ^ TABLES[1][b[6] as usize]
            ^ TABLES[0][b[7] as usize];
    }
    for &b in rest {
        c = TABLES[0][((c ^ u32::from(b)) & 255) as usize] ^ (c >> 8);
    }
    !c
}

#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend(v.to_le_bytes());
    }
    pub fn u128(&mut self, v: u128) {
        self.0.extend(v.to_le_bytes());
    }
    /// Seven bits per byte, small numbers first.
    pub fn var(&mut self, mut v: u64) {
        while v >= 128 {
            self.0.push(v as u8 | 128);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    pub fn str(&mut self, s: &str) {
        self.var(s.len() as u64);
        self.0.extend(s.as_bytes());
    }
    pub fn i8s(&mut self, v: &[i8]) {
        self.0.extend(v.iter().map(|&x| x as u8));
    }
}

pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or_else(|| corrupt("unexpected end"))?;
        self.0 = tail;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("length was checked"))
    }
    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    pub fn u32(&mut self) -> io::Result<u32> {
        self.array().map(u32::from_le_bytes)
    }
    pub fn u64(&mut self) -> io::Result<u64> {
        self.array().map(u64::from_le_bytes)
    }
    pub fn u128(&mut self) -> io::Result<u128> {
        self.array().map(u128::from_le_bytes)
    }
    pub fn var(&mut self) -> io::Result<u64> {
        let mut v = 0;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            v |= u64::from(b & 127) << shift;
            if b < 128 {
                return Ok(v);
            }
        }
        Err(corrupt("number too long"))
    }
    pub fn var32(&mut self) -> io::Result<u32> {
        u32::try_from(self.var()?).map_err(|_| corrupt("number too large"))
    }
    /// A count of items that each take at least one byte, so it cannot exceed what is left.
    /// This keeps a damaged count from causing a huge allocation.
    pub fn count(&mut self) -> io::Result<usize> {
        let n = self.var()? as usize;
        if n > self.0.len() { Err(corrupt("impossible count")) } else { Ok(n) }
    }
    pub fn str(&mut self) -> io::Result<&'a str> {
        let n = self.count()?;
        std::str::from_utf8(self.take(n)?).map_err(|_| corrupt("text is not UTF-8"))
    }
    pub fn i8s(&mut self, n: usize) -> io::Result<Vec<i8>> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn round_trip_and_truncation() {
        let mut w = Writer::default();
        for v in [0, 127, 128, u64::MAX] {
            w.var(v);
        }
        w.str("сайн");
        w.u128(7);
        let mut r = Reader(&w.0);
        for v in [0, 127, 128, u64::MAX] {
            assert_eq!(r.var().unwrap(), v);
        }
        assert_eq!(r.str().unwrap(), "сайн");
        assert_eq!(r.u128().unwrap(), 7);
        assert!(r.u8().is_err());
        assert!(Reader(&[255; 20]).var().is_err());
        assert!(Reader(&[200, 1, b'a']).str().is_err());
    }
}
