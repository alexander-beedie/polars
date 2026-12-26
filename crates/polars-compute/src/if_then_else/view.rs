use std::mem::MaybeUninit;

use polars_arrow::array::{Array, BinaryViewArray, MutablePlBinary, Utf8ViewArray, View};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;
use polars_buffer::Buffer;
use polars_utils::aliases::{InitHashMaps, PlHashMap};

use super::IfThenElseKernel;
use crate::if_then_else::scalar::if_then_else_broadcast_both_scalar_64;

// Makes a buffer and a set of views into that buffer from a set of strings.
// Does not allocate a buffer if not necessary.
fn make_buffer_and_views<const N: usize>(
    strings: [&[u8]; N],
    buffer_idx: u32,
) -> ([View; N], Option<Buffer<u8>>) {
    let mut buf_data = Vec::new();
    let views = strings.map(|s| {
        let offset = buf_data.len().try_into().unwrap();
        if s.len() > 12 {
            buf_data.extend(s);
        }
        View::new_from_bytes(s, buffer_idx, offset)
    });
    let buf = (!buf_data.is_empty()).then(|| buf_data.into());
    (views, buf)
}

fn finish_views(
    dtype: ArrowDataType,
    mut views: Vec<View>,
    buffers: &[Buffer<u8>],
    validity: Option<Bitmap>,
) -> BinaryViewArray {
    let mut used = vec![0usize; buffers.len()];
    for (i, view) in views.iter_mut().enumerate() {
        if validity.as_ref().is_some_and(|bits| !bits.get_bit(i)) {
            *view = View::default();
        }
        if !view.is_inline() {
            let count = &mut used[view.buffer_idx as usize];
            *count = (*count).saturating_add(view.length as usize);
        }
    }

    let mut builder = MutablePlBinary::new();
    let mut indexes = vec![None; buffers.len()];
    let mut shared = PlHashMap::new();
    for (i, buffer) in buffers.iter().enumerate() {
        if used[i] > 0 && used[i] >= buffer.len() / 4 {
            indexes[i] = Some(
                *shared
                    .entry((buffer.as_ptr(), buffer.len()))
                    .or_insert_with(|| builder.push_buffer(buffer.clone())),
            );
        }
    }
    for view in &mut views {
        if !view.is_inline() {
            let i = view.buffer_idx as usize;
            if let Some(index) = indexes[i] {
                view.buffer_idx = index;
            } else {
                let start = view.offset as usize;
                let bytes = &buffers[i][start..start + view.length as usize];
                *view = builder.push_value_into_buffer(bytes);
            }
        }
    }
    let buffers = builder.freeze().data_buffers().clone();
    // SAFETY: Each non-inline view points to an original shared buffer or bytes just written
    // by the builder; invalid views were cleared and validity still matches the views.
    unsafe {
        BinaryViewArray::new_unchecked_unknown_md(dtype, views.into(), buffers, validity, None)
    }
}

fn broadcast_one(
    mask: &Bitmap,
    scalar: &[u8],
    array: &BinaryViewArray,
    scalar_on_true: bool,
) -> BinaryViewArray {
    assert_eq!(mask.len(), array.len());
    let selected = if scalar_on_true {
        mask.set_bits()
    } else {
        mask.unset_bits()
    };
    if selected == 0 {
        if array.data_buffers().is_empty() {
            return array.clone();
        }
        return finish_views(
            array.dtype().clone(),
            array.views().clone().to_vec(),
            array.data_buffers(),
            array.validity().cloned(),
        );
    }

    let ([scalar_view], scalar_buffer) =
        make_buffer_and_views([scalar], array.data_buffers().len() as u32);
    let buffers: Vec<_> = array
        .data_buffers()
        .iter()
        .cloned()
        .chain(scalar_buffer)
        .collect();
    let views = super::if_then_else_loop_broadcast_false(
        scalar_on_true,
        mask,
        array.views(),
        scalar_view,
        if_then_else_broadcast_false_view_64,
    );
    let validity = if scalar_on_true {
        super::if_then_else_validity(mask, None, array.validity())
    } else {
        super::if_then_else_validity(mask, array.validity(), None)
    };

    finish_views(array.dtype().clone(), views, &buffers, validity)
}

impl IfThenElseKernel for BinaryViewArray {
    type Scalar<'a> = &'a [u8];

    fn if_then_else(mask: &Bitmap, if_true: &Self, if_false: &Self) -> Self {
        let combined_buffers;
        let false_buffer_idx_offset: u32;
        if Buffer::is_same_buffer(if_true.data_buffers(), if_false.data_buffers()) {
            // Share exact same buffers, no need to combine.
            combined_buffers = if_true.data_buffers().clone();
            false_buffer_idx_offset = 0;
        } else {
            // Put false buffers after true buffers.
            let true_buffers = if_true.data_buffers().iter().cloned();
            let false_buffers = if_false.data_buffers().iter().cloned();

            combined_buffers = true_buffers.chain(false_buffers).collect();
            false_buffer_idx_offset = if_true.data_buffers().len() as u32;
        }

        let views = super::if_then_else_loop(
            mask,
            if_true.views(),
            if_false.views(),
            |m, t, f, o| if_then_else_view_rest(m, t, f, o, false_buffer_idx_offset),
            |m, t, f, o| if_then_else_view_64(m, t, f, o, false_buffer_idx_offset),
        );

        let validity = super::if_then_else_validity(mask, if_true.validity(), if_false.validity());

        finish_views(if_true.dtype().clone(), views, &combined_buffers, validity)
    }

    fn if_then_else_broadcast_true(
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: &Self,
    ) -> Self {
        broadcast_one(mask, if_true, if_false, true)
    }

    fn if_then_else_broadcast_false(
        mask: &Bitmap,
        if_true: &Self,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        broadcast_one(mask, if_false, if_true, false)
    }

    fn if_then_else_broadcast_both(
        dtype: ArrowDataType,
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        let selected = mask.set_bits();
        let if_true = if selected == 0 { &[] } else { if_true };
        let if_false = if selected == mask.len() {
            &[]
        } else {
            if_false
        };
        let ([true_view, false_view], buffer) = make_buffer_and_views([if_true, if_false], 0);
        let buffers = buffer.into_iter().collect();
        let views = super::if_then_else_loop_broadcast_both(
            mask,
            true_view,
            false_view,
            if_then_else_broadcast_both_scalar_64,
        );

        // SAFETY: Each view is inline or points into the sole buffer at index 0, with offsets
        // created by make_buffer_and_views.
        unsafe {
            BinaryViewArray::new_unchecked_unknown_md(dtype, views.into(), buffers, None, None)
        }
    }
}

impl IfThenElseKernel for Utf8ViewArray {
    type Scalar<'a> = &'a str;

    fn if_then_else(mask: &Bitmap, if_true: &Self, if_false: &Self) -> Self {
        let ret =
            IfThenElseKernel::if_then_else(mask, &if_true.to_binview(), &if_false.to_binview());
        unsafe { ret.to_utf8view_unchecked() }
    }

    fn if_then_else_broadcast_true(
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: &Self,
    ) -> Self {
        let ret = IfThenElseKernel::if_then_else_broadcast_true(
            mask,
            if_true.as_bytes(),
            &if_false.to_binview(),
        );
        unsafe { ret.to_utf8view_unchecked() }
    }

    fn if_then_else_broadcast_false(
        mask: &Bitmap,
        if_true: &Self,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        let ret = IfThenElseKernel::if_then_else_broadcast_false(
            mask,
            &if_true.to_binview(),
            if_false.as_bytes(),
        );
        unsafe { ret.to_utf8view_unchecked() }
    }

    fn if_then_else_broadcast_both(
        dtype: ArrowDataType,
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        let ret: BinaryViewArray = IfThenElseKernel::if_then_else_broadcast_both(
            dtype,
            mask,
            if_true.as_bytes(),
            if_false.as_bytes(),
        );
        unsafe { ret.to_utf8view_unchecked() }
    }
}

pub fn if_then_else_view_rest(
    mask: u64,
    if_true: &[View],
    if_false: &[View],
    out: &mut [MaybeUninit<View>],
    false_buffer_idx_offset: u32,
) {
    assert!(if_true.len() <= out.len()); // Removes bounds checks in inner loop.
    let true_it = if_true.iter();
    let false_it = if_false.iter();
    for (i, (t, f)) in true_it.zip(false_it).enumerate() {
        // Written like this, this loop *should* be branchless.
        // Unfortunately we're still dependent on the compiler.
        let m = (mask >> i) & 1 != 0;
        let src = if m { t } else { f };
        let mut v = *src;
        let offset = if m | (v.length <= 12) {
            // Yes, | instead of || is intentional.
            0
        } else {
            false_buffer_idx_offset
        };
        v.buffer_idx += offset;
        out[i] = MaybeUninit::new(v);
    }
}

pub fn if_then_else_view_64(
    mask: u64,
    if_true: &[View; 64],
    if_false: &[View; 64],
    out: &mut [MaybeUninit<View>; 64],
    false_buffer_idx_offset: u32,
) {
    if_then_else_view_rest(mask, if_true, if_false, out, false_buffer_idx_offset)
}

// Using the scalar variant of this works, but was slower, we want to select a source pointer and
// then copy it. Using this version for the integers results in branches.
pub fn if_then_else_broadcast_false_view_64(
    mask: u64,
    if_true: &[View; 64],
    if_false: View,
    out: &mut [MaybeUninit<View>; 64],
) {
    assert!(if_true.len() == out.len()); // Removes bounds checks in inner loop.
    for (i, t) in if_true.iter().enumerate() {
        let src = if (mask >> i) & 1 != 0 { t } else { &if_false };
        out[i] = MaybeUninit::new(*src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_shares_buffers() {
        let scalar = b"long-enough-value";
        let nulls = BinaryViewArray::new_null(ArrowDataType::BinaryView, 4);
        let mask = Bitmap::from_iter([true, false, true, false]);
        let out = broadcast_one(&mask, scalar, &nulls, true);
        assert_eq!(out.data_buffers()[0].len(), scalar.len());
        assert_eq!(out.views()[1].length, 0);
        let out = broadcast_one(&Bitmap::new_zeroed(4), scalar, &nulls, true);
        assert_eq!(out.views().as_ptr(), nulls.views().as_ptr());
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn broadcast_checks_length_before_shortcut() {
        let nulls = BinaryViewArray::new_null(ArrowDataType::BinaryView, 3);
        broadcast_one(&Bitmap::new_zeroed(2), b"x", &nulls, true);
    }
}
