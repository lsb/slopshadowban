//! Weight buffers that are either owned or borrowed from a memory-mapped file (zero-copy).

use std::ops::Deref;

pub enum Buf<T: 'static> {
    Owned(Vec<T>),
    /// Borrowed from a memory map that the owning `Model` keeps alive.
    Mapped(&'static [T]),
}

impl<T> Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Buf::Owned(v) => v,
            Buf::Mapped(s) => s,
        }
    }
}

impl<T> From<Vec<T>> for Buf<T> {
    fn from(v: Vec<T>) -> Self {
        Buf::Owned(v)
    }
}

impl<T: Clone> Clone for Buf<T> {
    fn clone(&self) -> Self {
        match self {
            Buf::Owned(v) => Buf::Owned(v.clone()),
            Buf::Mapped(s) => Buf::Mapped(s),
        }
    }
}

impl<T> Buf<T> {
    pub fn is_mapped(&self) -> bool {
        matches!(self, Buf::Mapped(_))
    }
}

/// Plain little-endian numeric types that may be viewed directly from file bytes.
pub trait Pod: Copy + 'static {}
impl Pod for f32 {}
impl Pod for u16 {}
impl Pod for i8 {}
impl Pod for u8 {}
impl Pod for i32 {}
impl Pod for i64 {}

/// View `bytes` as `[T]` without copying when aligned, else copy.
/// Safety: `bytes` must stay valid for the life of the program's use of the result (the
/// caller keeps the memory map alive in the model), and the host must be little-endian.
pub unsafe fn view<T: Pod>(bytes: &'static [u8]) -> Buf<T> {
    const { assert!(cfg!(target_endian = "little")) };
    let n = size_of::<T>();
    assert_eq!(bytes.len() % n, 0);
    if (bytes.as_ptr() as usize) % align_of::<T>() == 0 {
        Buf::Mapped(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, bytes.len() / n) })
    } else {
        let mut v = Vec::<T>::with_capacity(bytes.len() / n);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, bytes.len());
            v.set_len(bytes.len() / n);
        }
        Buf::Owned(v)
    }
}

/// Raw little-endian bytes of a slice, for writing.
pub fn bytes_of<T: Pod>(v: &[T]) -> Vec<u8> {
    const { assert!(cfg!(target_endian = "little")) };
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }.to_vec()
}
