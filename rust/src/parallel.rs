//! Small parallel/sequential abstraction.
//!
//! With the `parallel` feature (native builds) these helpers use rayon. Without
//! it (wasm, or `--no-default-features`) they fall back to sequential
//! iterators, so the whole pipeline still compiles and runs single-threaded.

#[cfg(feature = "parallel")]
pub fn num_threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(not(feature = "parallel"))]
pub fn num_threads() -> usize {
    1
}

#[cfg(feature = "parallel")]
pub fn for_each_chunk_mut<T, F>(data: &mut [T], chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    use rayon::prelude::*;
    data.par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(i, part)| f(i, part));
}

#[cfg(not(feature = "parallel"))]
pub fn for_each_chunk_mut<T, F: Fn(usize, &mut [T])>(data: &mut [T], chunk: usize, f: F) {
    for (i, part) in data.chunks_mut(chunk).enumerate() {
        f(i, part);
    }
}

#[cfg(feature = "parallel")]
pub fn for_each_mut<T, F>(data: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync + Send,
{
    use rayon::prelude::*;
    data.par_iter_mut().enumerate().for_each(|(i, x)| f(i, x));
}

#[cfg(not(feature = "parallel"))]
pub fn for_each_mut<T, F: Fn(usize, &mut T)>(data: &mut [T], f: F) {
    for (i, x) in data.iter_mut().enumerate() {
        f(i, x);
    }
}

#[cfg(feature = "parallel")]
pub fn map_range<T, F>(range: std::ops::Range<usize>, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    use rayon::prelude::*;
    range.into_par_iter().map(f).collect()
}

#[cfg(not(feature = "parallel"))]
pub fn map_range<T, F: Fn(usize) -> T>(range: std::ops::Range<usize>, f: F) -> Vec<T> {
    range.map(f).collect()
}

#[cfg(feature = "parallel")]
pub fn map_slice<T, U, F>(data: &[T], f: F) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&T) -> U + Sync + Send,
{
    use rayon::prelude::*;
    data.par_iter().map(f).collect()
}

#[cfg(not(feature = "parallel"))]
pub fn map_slice<T, U, F: Fn(&T) -> U>(data: &[T], f: F) -> Vec<U> {
    data.iter().map(f).collect()
}

#[cfg(feature = "parallel")]
pub fn sum_map<T, F>(data: &[T], f: F) -> f64
where
    T: Sync,
    F: Fn(&T) -> f64 + Sync + Send,
{
    use rayon::prelude::*;
    data.par_iter().map(f).sum()
}

#[cfg(not(feature = "parallel"))]
pub fn sum_map<T, F: Fn(&T) -> f64>(data: &[T], f: F) -> f64 {
    data.iter().map(f).sum()
}

#[cfg(feature = "parallel")]
pub fn sort_unstable<T: Send + Ord>(data: &mut [T]) {
    use rayon::prelude::*;
    data.par_sort_unstable();
}

#[cfg(not(feature = "parallel"))]
pub fn sort_unstable<T: Ord>(data: &mut [T]) {
    data.sort_unstable();
}
