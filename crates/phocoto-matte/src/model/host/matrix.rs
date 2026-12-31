//! Matrix products on one core.

/// Borrowed matrix whose rows and columns may be spread out in memory.
#[derive(Debug, Clone, Copy)]
pub(super) struct Matrix<'a> {
    values: &'a [f32],
    rows: usize,
    columns: usize,
    row_stride: usize,
    column_stride: usize,
}

impl<'a> Matrix<'a> {
    /// Rows that follow each other without gaps.
    pub(super) fn dense(values: &'a [f32], columns: usize) -> Self {
        Self::spread(values, [values.len() / columns, columns], columns)
    }

    /// Rows that start `row_stride` values apart.
    pub(super) fn spread(
        values: &'a [f32],
        [rows, columns]: [usize; 2],
        row_stride: usize,
    ) -> Self {
        Self {
            values,
            rows,
            columns,
            row_stride,
            column_stride: 1,
        }
    }

    pub(super) fn transposed(self) -> Self {
        Self {
            rows: self.columns,
            columns: self.rows,
            row_stride: self.column_stride,
            column_stride: self.row_stride,
            ..self
        }
    }

    /// Number of values between the first and the end of the last element.
    fn extent(&self) -> Option<usize> {
        let row_span = self.rows.checked_sub(1)?.checked_mul(self.row_stride)?;
        let col_span = self
            .columns
            .checked_sub(1)?
            .checked_mul(self.column_stride)?;
        row_span.checked_add(col_span)?.checked_add(1)
    }
}

/// What happens to the previous contents of the target of [`multiply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Previous {
    Discard,
    Keep,
}

/// Writes `scale * left * right` to the rows of `out`, which start `stride`
/// values apart, or adds it to them.
pub(super) fn multiply(
    out: &mut [f32],
    stride: usize,
    left: Matrix<'_>,
    right: Matrix<'_>,
    scale: f32,
    previous: Previous,
) {
    let (rows, columns, depth) = (left.rows, right.columns, left.columns);
    assert_eq!(depth, right.rows, "inner dimensions must match");
    if rows == 0 || columns == 0 || depth == 0 {
        return;
    }
    assert!(
        left.extent()
            .is_some_and(|extent| extent <= left.values.len())
            && right
                .extent()
                .is_some_and(|extent| extent <= right.values.len()),
        "both factors must lie inside their slices"
    );
    let required = rows
        .checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|span| span.checked_add(columns));
    assert!(
        columns <= stride && required.is_some_and(|len| len <= out.len()),
        "the rows of the product must fit into the target without overlapping"
    );
    let step = |stride: usize| isize::try_from(stride).expect("slices are shorter than isize::MAX");
    // SAFETY: the assertions above keep every element that is read or written
    // inside the three slices, and `out` is borrowed exclusively.
    unsafe {
        gemm::gemm(
            rows,
            columns,
            depth,
            out.as_mut_ptr(),
            1,
            step(stride),
            previous == Previous::Keep,
            left.values.as_ptr(),
            step(left.column_stride),
            step(left.row_stride),
            right.values.as_ptr(),
            step(right.column_stride),
            step(right.row_stride),
            1.0_f32,
            scale,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiply_should_support_strides_and_accumulation() {
        let left = [1.0, 2.0, 9.0, 3.0, 4.0, 9.0];
        let right = [1.0, 0.0, 5.0, 1.0];
        let mut out = vec![1.0; 6];
        multiply(
            &mut out,
            3,
            Matrix::spread(&left, [2, 2], 3),
            Matrix::dense(&right, 2).transposed(),
            2.0,
            Previous::Keep,
        );
        assert_eq!(
            out,
            [3.0, 15.0, 1.0, 7.0, 39.0, 1.0],
            "adds 2 * [[1, 2], [3, 4]] * [[1, 5], [0, 1]] and skips the gaps"
        );
    }

    #[test]
    #[should_panic(expected = "inside their slices")]
    fn multiply_should_reject_factors_that_leave_their_slice() {
        let values = [0.0; 4];
        multiply(
            &mut [0.0; 4],
            2,
            Matrix::spread(&values, [2, 2], 3),
            Matrix::dense(&values, 2),
            1.0,
            Previous::Discard,
        );
    }

    #[test]
    #[should_panic(expected = "inside their slices")]
    fn multiply_should_reject_overflowing_stride() {
        let values = [0.0; 4];
        multiply(
            &mut [0.0; 4],
            2,
            Matrix::spread(&values, [2, 2], usize::MAX),
            Matrix::dense(&values, 2),
            1.0,
            Previous::Discard,
        );
    }
}
