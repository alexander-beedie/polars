use std::borrow::Cow;

use polars_arrow::bitmap::Bitmap;
#[cfg(feature = "dtype-union")]
use polars_arrow::bitmap::BitmapBuilder;
use polars_arrow::compute::utils::{combine_validities_and, combine_validities_and_not};
use polars_compute::if_then_else::IfThenElseKernel;
use polars_error::PolarsContext;
use polars_utils::broadcast::broadcast_len;

#[cfg(feature = "object")]
use crate::chunked_array::object::ObjectArray;
use crate::prelude::*;
use crate::utils::{align_chunks_binary, align_chunks_ternary};

const SHAPE_MISMATCH_STR: &str =
    "shapes of `self`, `mask` and `other` are not suitable for `zip_with` operation";

fn if_then_else_broadcast_mask<T: PolarsDataType>(
    mask: bool,
    if_true: &ChunkedArray<T>,
    if_false: &ChunkedArray<T>,
) -> PolarsResult<ChunkedArray<T>>
where
    ChunkedArray<T>: ChunkExpandAtIndex<T>,
{
    let len = broadcast_len([if_true.len(), if_false.len()]).context(SHAPE_MISMATCH_STR)?;
    let src = if mask { if_true } else { if_false };
    let mut ret = src.broadcast_to(len)?.into_owned();
    if ret.name() != if_true.name() {
        ret.rename(if_true.name().clone());
    }
    Ok(ret)
}

fn bool_null_to_false(mask: &BooleanArray) -> Bitmap {
    if mask.null_count() == 0 {
        mask.values().clone()
    } else {
        mask.true_and_valid()
    }
}

/// Selects values from `ca` or a null scalar according to `mask`.
///
/// If the mask itself has validity, those null bits are converted to false.
fn combine_validities_chunked<T: PolarsDataType>(
    ca: &ChunkedArray<T>,
    mask: &BooleanChunked,
    null_on_true: bool,
) -> ChunkedArray<T>
where
    T::Array: for<'a> IfThenElseKernel<Scalar<'a> = T::Physical<'a>>,
{
    let dtype = ca.dtype();
    let view = dtype.is_string() || dtype.is_binary();
    let variable_width = (view || dtype.is_nested()) && dtype.byte_width().is_none();
    let combine = if null_on_true {
        combine_validities_and_not
    } else {
        combine_validities_and
    };
    let (mask_al, ca_al) = align_chunks_binary(mask, ca);
    let chunks = ca_al
        .downcast_iter()
        .zip(mask_al.downcast_iter())
        .map(|(a, m)| {
            let bm = bool_null_to_false(m);
            if !variable_width {
                return a
                    .clone()
                    .with_validity_typed(combine(a.validity(), Some(&bm)));
            }
            let valid = a.len() - a.null_count();
            let selected = a
                .validity()
                .map_or_else(|| bm.set_bits(), |v| v.num_intersections_with(&bm));
            let selected = if null_on_true {
                valid - selected
            } else {
                selected
            };
            if selected > 0 && selected == valid && !view {
                return a.clone();
            }
            let null = T::Array::full_null(m.len(), a.dtype().clone());
            match (selected, null_on_true) {
                (0, _) => null,
                (_, true) => IfThenElseKernel::if_then_else(&bm, &null, a),
                _ => IfThenElseKernel::if_then_else(&bm, a, &null),
            }
        });
    ChunkedArray::from_chunk_iter_like(ca, chunks)
}

fn zip_with_scalar<T: PolarsDataType>(
    values: &ChunkedArray<T>,
    mask: &BooleanChunked,
    scalar: &ChunkedArray<T>,
    scalar_on_true: bool,
) -> ChunkedArray<T>
where
    T::Array: for<'a> IfThenElseKernel<Scalar<'a> = T::Physical<'a>>,
{
    if values.dtype().is_string() || values.dtype().is_binary() {
        let trues = mask.num_trues();
        if (scalar_on_true && trues == 0) || (!scalar_on_true && trues == mask.len()) {
            return align_chunks_binary(mask, values).1.into_owned();
        }
    }
    let Some(value) = scalar.get(0) else {
        return combine_validities_chunked(values, mask, scalar_on_true);
    };
    let (mask_al, values_al) = align_chunks_binary(mask, values);
    let chunks = mask_al
        .downcast_iter()
        .zip(values_al.downcast_iter())
        .map(|(m, a)| {
            let bm = bool_null_to_false(m);
            let value = value.clone();
            if scalar_on_true {
                T::Array::if_then_else_broadcast_true(&bm, value, a)
            } else {
                T::Array::if_then_else_broadcast_false(&bm, a, value)
            }
        });
    ChunkedArray::from_chunk_iter_like(values, chunks)
}

impl<T> ChunkZip<T> for ChunkedArray<T>
where
    T: PolarsDataType<IsStruct = FalseT>,
    T::Array: for<'a> IfThenElseKernel<Scalar<'a> = T::Physical<'a>>,
    ChunkedArray<T>: ChunkExpandAtIndex<T>,
{
    fn zip_with(
        &self,
        mask: &BooleanChunked,
        other: &ChunkedArray<T>,
    ) -> PolarsResult<ChunkedArray<T>> {
        // Broadcast mask.
        if mask.len() == 1 {
            return if_then_else_broadcast_mask(mask.get(0).unwrap_or(false), self, other);
        }
        let length =
            broadcast_len([self.len(), mask.len(), other.len()]).context(SHAPE_MISMATCH_STR)?;

        // Nested scalars cannot be expanded without copying their children into null rows.
        let full_null = || Self::full_null_like(self, length).match_chunks(mask.chunk_lengths());
        let nulls = (self.len() == 1
            && other.len() == 1
            && self.null_count() != other.null_count()
            && self.dtype().is_nested()
            && self.dtype().byte_width().is_none())
        .then(full_null);
        let (if_true, if_false) = match nulls.as_ref() {
            Some(nulls) if self.null_count() == 1 => (nulls, other),
            Some(nulls) => (self, nulls),
            None => (self, other),
        };

        // Broadcast both.
        let ret = if if_true.len() == 1 && if_false.len() == 1 {
            match (if_true.get(0), if_false.get(0)) {
                (None, None) => full_null(),
                (None, Some(_)) => {
                    combine_validities_chunked(&if_false.new_from_index(0, mask.len()), mask, true)
                },
                (Some(_), None) => {
                    combine_validities_chunked(&if_true.new_from_index(0, mask.len()), mask, false)
                },
                (Some(t), Some(f)) => {
                    let dtype = if_true.downcast_iter().next().unwrap().dtype();
                    let chunks = mask.downcast_iter().map(|m| {
                        let bm = bool_null_to_false(m);
                        let t = t.clone();
                        let f = f.clone();
                        IfThenElseKernel::if_then_else_broadcast_both(dtype.clone(), &bm, t, f)
                    });
                    ChunkedArray::from_chunk_iter_like(if_true, chunks)
                },
            }

        // Broadcast neither.
        } else if if_true.len() == if_false.len() {
            let (mask_al, if_true_al, if_false_al) = align_chunks_ternary(mask, if_true, if_false);
            let chunks = mask_al
                .downcast_iter()
                .zip(if_true_al.downcast_iter())
                .zip(if_false_al.downcast_iter())
                .map(|((m, t), f)| IfThenElseKernel::if_then_else(&bool_null_to_false(m), t, f));
            ChunkedArray::from_chunk_iter_like(if_true, chunks)

        // Broadcast one value.
        } else if if_true.len() == 1 {
            zip_with_scalar(if_false, mask, if_true, true)
        } else {
            zip_with_scalar(if_true, mask, if_false, false)
        };

        Ok(ret.with_name(if_true.name().clone()))
    }
}

// Basic implementation for ObjectArray.
#[cfg(feature = "object")]
impl<T: PolarsObject> IfThenElseKernel for ObjectArray<T> {
    type Scalar<'a> = &'a T;

    fn if_then_else(mask: &Bitmap, if_true: &Self, if_false: &Self) -> Self {
        mask.iter()
            .zip(if_true.iter())
            .zip(if_false.iter())
            .map(|((m, t), f)| if m { t } else { f })
            .collect_arr()
    }

    fn if_then_else_broadcast_true(
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: &Self,
    ) -> Self {
        mask.iter()
            .zip(if_false.iter())
            .map(|(m, f)| if m { Some(if_true) } else { f })
            .collect_arr()
    }

    fn if_then_else_broadcast_false(
        mask: &Bitmap,
        if_true: &Self,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        mask.iter()
            .zip(if_true.iter())
            .map(|(m, t)| if m { t } else { Some(if_false) })
            .collect_arr()
    }

    fn if_then_else_broadcast_both(
        _dtype: ArrowDataType,
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        mask.iter()
            .map(|m| if m { if_true } else { if_false })
            .collect_arr()
    }
}

#[cfg(feature = "dtype-struct")]
impl ChunkZip<StructType> for StructChunked {
    fn zip_with(
        &self,
        mask: &BooleanChunked,
        other: &ChunkedArray<StructType>,
    ) -> PolarsResult<ChunkedArray<StructType>> {
        if mask.length == 1 {
            // pl.when(None) <=> pl.when(False)
            return if_then_else_broadcast_mask(mask.get(0).unwrap_or(false), self, other);
        }
        let length =
            broadcast_len([self.length, mask.length, other.length]).context(SHAPE_MISMATCH_STR)?;

        // Align the chunks of the full-length inputs only: the field zips broadcast a unit-length
        // side, and broadcasting it here would copy its (possibly nested) value into every row.
        // `align_chunks_binary` takes the mask first so that mismatched boundaries rechunk the
        // mask, not the struct.
        let (if_true, if_false, mask) = match (self.length == length, other.length == length) {
            (true, true) => align_chunks_ternary(self, other, mask),
            (true, false) => {
                let (mask, if_true) = align_chunks_binary(mask, self);
                (if_true, Cow::Borrowed(other), mask)
            },
            (false, true) => {
                let (mask, if_false) = align_chunks_binary(mask, other);
                (Cow::Borrowed(self), if_false, mask)
            },
            (false, false) => (
                Cow::Borrowed(self),
                Cow::Borrowed(other),
                Cow::Borrowed(mask),
            ),
        };

        // A null mask selects the false side for every field.
        let mask = if mask.has_nulls() {
            Cow::Owned(mask.apply_kernel(&|m| {
                BooleanArray::from_data_default(bool_null_to_false(m), None).boxed()
            }))
        } else {
            mask
        };

        // Zip all the fields.
        let fields = if_true
            .fields_as_series()
            .iter()
            .zip(if_false.fields_as_series())
            .map(|(lhs, rhs)| lhs.zip_with_same_type(&mask, &rhs))
            .collect::<PolarsResult<Vec<_>>>()?;

        let mut out = StructChunked::from_series(self.name().clone(), length, fields.iter())?;

        // Zip the outer validities. A null mask selects the false side.
        if if_true.null_count() + if_false.null_count() > 0 {
            let validity = if_true
                .is_not_null()
                .zip_with(&mask, &if_false.is_not_null())?;
            let mut remaining = validity.rechunk().downcast_as_array().values().clone();
            if remaining.unset_bits() > 0 {
                // The field zips can produce different chunk boundaries from the inputs.
                // SAFETY: Only validity changes, and compute_len refreshes the null count.
                for chunk in unsafe { out.downcast_iter_mut() } {
                    let (part, rest) = remaining.split_at(chunk.len());
                    chunk.set_validity((part.unset_bits() > 0).then_some(part));
                    remaining = rest;
                }
                out.compute_len();
            }
        }

        Ok(out)
    }
}

#[cfg(feature = "dtype-union")]
impl ChunkZip<UnionType> for UnionChunked {
    fn zip_with(&self, mask: &BooleanChunked, other: &UnionChunked) -> PolarsResult<UnionChunked> {
        polars_ensure!(
            self.dtype() == other.dtype(),
            SchemaMismatch: "cannot zip unions of dtypes {} and {}", self.dtype(), other.dtype()
        );
        if mask.len() == 1 {
            return if_then_else_broadcast_mask(mask.get(0).unwrap_or(false), self, other);
        }
        broadcast_len([self.len(), mask.len(), other.len()]).context(SHAPE_MISMATCH_STR)?;

        // Multi-chunk alignment requires equal lengths, so leave scalars out.
        let (mask, left, right) = match (self.len(), other.len()) {
            (1, 1) => (
                Cow::Borrowed(mask),
                Cow::Borrowed(self),
                Cow::Borrowed(other),
            ),
            (1, _) => {
                let (m, r) = align_chunks_binary(mask, other);
                (m, Cow::Borrowed(self), r)
            },
            (_, 1) => {
                let (m, l) = align_chunks_binary(mask, self);
                (m, l, Cow::Borrowed(other))
            },
            _ => align_chunks_ternary(mask, self, other),
        };

        fn side_chunks(ca: &UnionChunked) -> impl Iterator<Item = &LargeUnionArray> {
            let mut chunks = ca.downcast_iter();
            if ca.len() == 1 {
                let scalar = chunks.find(|a| !a.is_empty()).unwrap();
                either::Either::Left(std::iter::repeat(scalar))
            } else {
                either::Either::Right(chunks)
            }
        }

        let chunks = mask
            .downcast_iter()
            .zip(side_chunks(&left))
            .zip(side_chunks(&right))
            .map(|((m, l), r)| {
                let selected = bool_null_to_false(m);
                // Copying runs beats bulk gathers once runs average 16 rows or more.
                if selected.num_edges() * 16 <= selected.len() {
                    zip_runs(&selected, [l, r])
                } else {
                    zip_chunk(&selected, [l, r])
                }
                .boxed()
            })
            .collect();
        // SAFETY: the chunks have the physical dtype of `self`.
        Ok(unsafe { self.copy_with_chunks(chunks) })
    }
}

/// Copies one run at a time from `sides[0]` where `selected` is set and `sides[1]` elsewhere.
#[cfg(feature = "dtype-union")]
fn zip_runs(selected: &Bitmap, sides: [&LargeUnionArray; 2]) -> LargeUnionArray {
    use polars_arrow::array::LargeUnionArrayBuilder;
    use polars_arrow::array::builder::{ShareStrategy, StaticArrayBuilder};
    use polars_compute::if_then_else::if_then_else_extend;

    let mut builder = LargeUnionArrayBuilder::new(sides[0].dtype().clone());
    builder.reserve(selected.len());
    let [extend_true, extend_false] = sides.map(|a| {
        let broadcast = a.len() != selected.len();
        move |b: &mut LargeUnionArrayBuilder, start, len| {
            if broadcast {
                b.subslice_extend_each_repeated(a, 0, 1, len, ShareStrategy::Always);
            } else {
                b.subslice_extend(a, start, len, ShareStrategy::Always);
            }
        }
    });
    if_then_else_extend(&mut builder, selected, extend_true, extend_false);
    builder.freeze()
}

/// For short runs, gathers each side's contribution to each child and interleaves them in row order.
#[cfg(feature = "dtype-union")]
fn zip_chunk(selected: &Bitmap, sides: [&LargeUnionArray; 2]) -> LargeUnionArray {
    use polars_arrow::array::ChildPositions;
    use polars_compute::gather::gather_child;

    let n = selected.len();
    let mut variants: Vec<_> = (0..sides[0].fields().len())
        .map(|t| {
            let positions = sides.map(|a| ChildPositions::new(a.fields()[t].len()));
            (positions, BitmapBuilder::new())
        })
        .collect();
    let mut types = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    let mut validity = BitmapBuilder::with_capacity(n);
    for r in 0..n {
        let s = usize::from(!selected.get_bit(r));
        let arr = sides[s];
        let i = if arr.len() == 1 { 0 } else { r };
        let (t, pos) = if arr.is_valid(i) {
            // SAFETY: `is_valid` checked the row index.
            let (t, pos) = unsafe { arr.index_unchecked(i) };
            (t, Some(pos))
        } else {
            // Null rows get a null placeholder in child 0.
            (0, None)
        };
        let (positions, from_second) = &mut variants[t];
        types.push(t as i8);
        offsets.push(from_second.len() as i64);
        positions[s].push(pos);
        from_second.push(s == 1);
        validity.push(pos.is_some());
    }

    let children = variants
        .into_iter()
        .enumerate()
        .map(|(t, ([first, second], from_second))| {
            let take = |s: usize, positions| {
                // SAFETY: each queue was sized for this child and holds only its offsets or nulls.
                unsafe { gather_child(sides[s].fields()[t].as_ref(), positions) }
            };
            if second.is_empty() {
                return take(0, first);
            }
            if first.is_empty() {
                return take(1, second);
            }

            let a = take(0, first);
            let b = take(1, second);
            let both =
                polars_arrow::compute::concatenate::concatenate(&[a.as_ref(), b.as_ref()]).unwrap();
            let mut order = ChildPositions::new(both.len());
            let (mut next_a, mut next_b) = (0, a.len());
            for second in from_second.freeze().iter() {
                let next = if second { &mut next_b } else { &mut next_a };
                order.push(Some(*next));
                *next += 1;
            }
            // SAFETY: every position is below `a.len() + b.len()`.
            unsafe { gather_child(both.as_ref(), order) }
        })
        .collect();
    // SAFETY: every row's slot points at its value, or a null for a null row, in its variant's
    // child, and the slots of each child are increasing.
    unsafe {
        LargeUnionArray::new_unchecked(
            sides[0].dtype().clone(),
            types.into(),
            offsets.into(),
            children,
            validity.into_opt_validity(),
        )
    }
}
