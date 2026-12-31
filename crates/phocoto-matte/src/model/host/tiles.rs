//! Work sharing between cores.

use std::cell::Cell;

use rayon::prelude::*;

/// Splits a matrix with `columns` values per row into tiles of up to `rows` rows
/// and fills them on all cores. `fill` receives the first row of its tile.
pub(super) fn fill_tiles(
    out: &mut [f32],
    columns: usize,
    rows: usize,
    fill: impl Fn(usize, &mut [f32]) + Sync,
) {
    out.par_chunks_mut(rows * columns)
        .enumerate()
        .for_each(|(index, tile)| fill(index * rows, tile));
}

/// Rows per tile that give every core several tiles without exceeding `most`.
pub(super) fn tile_rows(rows: usize, most: usize) -> usize {
    (rows / (2 * rayon::current_num_threads())).clamp(1, most)
}

/// Lends buffers with arbitrary contents that are reused by later tiles on the
/// same thread.
pub(super) fn with_scratch<const N: usize>(
    lengths: [usize; N],
    work: impl FnOnce([&mut [f32]; N]),
) {
    thread_local! {
        static SCRATCH: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    }
    let mut buffer = SCRATCH.take();
    let total = lengths.iter().sum();
    if buffer.len() < total {
        buffer.resize(total, 0.0);
    }
    let mut rest = buffer.as_mut_slice();
    work(lengths.map(|length| {
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(length);
        rest = tail;
        part
    }));
    SCRATCH.set(buffer);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_tiles_should_pass_the_first_row_of_every_tile() {
        let mut out = vec![0.0; 7 * 2];
        fill_tiles(&mut out, 2, 3, |first, tile| {
            assert_eq!(first % 3, 0, "tiles start at multiples of their height");
            tile.fill(if first == 6 { 2.0 } else { 1.0 });
        });
        assert_eq!(
            out,
            [vec![1.0; 12], vec![2.0; 2]].concat(),
            "the last tile only holds the remaining row"
        );
    }

    #[test]
    fn with_scratch_should_allow_nested_use() {
        with_scratch([4, 2], |[outer, _]| {
            outer.fill(1.0);
            with_scratch([8], |[inner]| inner.fill(2.0));
            assert_eq!(outer, [1.0; 4], "buffers never overlap");
        });
    }
}
