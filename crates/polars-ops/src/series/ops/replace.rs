use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_core::series::arithmetic::coerce_lhs_rhs;
use polars_core::utils::try_get_supertype;
use polars_defs::join::{JoinArgs, JoinType};
use polars_error::polars_ensure;

#[cfg(feature = "dtype-categorical")]
use super::categorical::{categories_present, to_known_categories};
use crate::frame::join::*;
use crate::prelude::*;

const KEY: PlSmallStr = PlSmallStr::from_static("__POLARS_REPLACE_OLD");
const VALUE: PlSmallStr = PlSmallStr::from_static("__POLARS_REPLACE_NEW");
const MATCHED: PlSmallStr = PlSmallStr::from_static("__POLARS_REPLACE_MASK");

fn prepare_replacements(
    fnname: &str,
    s: &Series,
    old: &ListChunked,
    new: &ListChunked,
    default: Option<&Series>,
) -> PolarsResult<(Series, Series)> {
    let mut length = s.len();
    let args = [
        ("old", old.len()),
        ("new", new.len()),
        ("default", default.map_or(1, |d| d.len())),
    ];
    for (i, (name, len)) in args.into_iter().enumerate() {
        if length == 1 {
            length = len;
        } else if len != 1 && len != length {
            polars_bail!(
                length_mismatch = fnname,
                len,
                length,
                argument = name,
                argument_idx = i + 1
            );
        }
    }
    polars_ensure!(
        old.len() == 1 && new.len() == 1,
        nyi = "`{fnname}` with a replacement pattern per row"
    );
    let options = ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    };
    let old = old.explode(options)?;
    let new = new.explode(options)?;
    polars_ensure!(
        default.is_none_or(|d| d.len() == 1 || d.len() == s.len()),
        InvalidOperation: "`default` input for `replace_strict` must have the same length as the input or have length 1"
    );
    polars_ensure!(
        old.is_empty() || new.len() == 1 || new.len() == old.len(),
        InvalidOperation: "`new` input for `replace` must have the same length as `old` or have length 1"
    );
    Ok((old, new))
}

/// Replace values by different values of the same data type.
pub fn replace(s: &Series, old: &ListChunked, new: &ListChunked) -> PolarsResult<Series> {
    let (old, new) = prepare_replacements("replace", s, old, new, None)?;
    if old.is_empty() {
        return Ok(s.clone());
    }
    let (old, new) = cast_replacements(s, old, new, Some(s.dtype()), CastOptions::Strict)?;
    if old.is_empty() {
        // Every key was dropped: check `new` as the zip with `s` would have.
        try_get_supertype(new.dtype(), s.dtype())?;
        return Ok(s.clone());
    }

    replace_values(s, old, new, Some(s))
}

/// Replace all values by different values.
///
/// Unmatched values are replaced by a default value.
pub fn replace_or_default(
    s: &Series,
    old: &ListChunked,
    new: &ListChunked,
    default: &Series,
    return_dtype: Option<DataType>,
) -> PolarsResult<Series> {
    let (old, new) = prepare_replacements("replace_strict", s, old, new, Some(default))?;
    let was_multi = new.len() > 1;
    let return_dtype = match return_dtype {
        Some(dtype) => dtype,
        None => try_get_supertype(new.dtype(), default.dtype())?,
    };
    let cast_default = !cast_may_add_categories(default.dtype(), &return_dtype);
    if old.is_empty() {
        if s.is_empty() && !cast_default {
            return Ok(Series::new_empty(s.name().clone(), &return_dtype));
        }
        return default.cast(&return_dtype)?.broadcast_owned_to(s.len());
    }
    let default = if cast_default {
        &default.cast(&return_dtype)?
    } else {
        default
    };
    let (old, new) = cast_replacements(s, old, new, Some(&return_dtype), CastOptions::NonStrict)?;
    // A mapping pruned to one key must give the join's result, which a single zip would not
    // when no row or every row matches: the zip coerces the replacement with the default.
    if was_multi && new.len() == 1 {
        let mask = get_replacement_mask(s, &old)?;
        return match mask.num_trues() {
            0 => replace_no_matches(s, new.clear(), Some(default)),
            n if n == s.len() && !new.has_nulls() => new.broadcast_owned_to(n),
            _ => zip_with_default(&new, &mask, default),
        };
    }
    replace_values(s, old, new, Some(default))
}

/// Replace all values by different values.
///
/// Raises an error if not all values were replaced.
pub fn replace_strict(
    s: &Series,
    old: &ListChunked,
    new: &ListChunked,
    return_dtype: Option<DataType>,
) -> PolarsResult<Series> {
    let (old, new) = prepare_replacements("replace_strict", s, old, new, None)?;

    if old.is_empty() {
        polars_ensure!(
            s.len() == s.null_count(),
            InvalidOperation: "must specify which values to replace"
        );
        return Ok(s.clone());
    }

    // Extra check because strict_cast is too permissive, e.g. allows string -> struct cast.
    if old.dtype().can_cast_to(s.dtype()) != Some(true) {
        polars_bail!(
            InvalidOperation: "cannot use values of type `{}` to replace values in a column of type `{}`",
            old.dtype(),
            s.dtype()
        )
    }

    let (old, new) = cast_replacements(s, old, new, return_dtype.as_ref(), CastOptions::Strict)?;
    replace_values(s, old, new, None)
}

/// Whether a cast can add categories. False for nested dtypes, which are cast in full to check them.
fn cast_may_add_categories(from: &DataType, to: &DataType) -> bool {
    cfg!(feature = "dtype-categorical")
        && to.is_categorical()
        && from != to
        && (from.is_string() || from.is_categorical() || from.is_enum())
}

/// Drops the keys without a category in the Categorical `s` and, if `drop_absent`, the keys
/// absent from `s`, with their replacements. A single replacement is kept as is.
#[cfg(feature = "dtype-categorical")]
fn prune_replacements(
    s: &Series,
    old: Series,
    new: Series,
    drop_absent: bool,
) -> PolarsResult<(Series, Series)> {
    let was_null = old.is_null();
    let known = if old.dtype() == s.dtype() {
        old
    } else {
        to_known_categories(old.cast(&DataType::String)?.str()?, s.dtype())?
    };
    // Unknown strings map to null, but an original null key can still match.
    let mut kept = &known.is_not_null() | &was_null;
    if drop_absent {
        kept = &kept & &categories_present(s, &known)?;
    }
    let new = if new.len() == 1 {
        new
    } else {
        new.filter(&kept)?
    };
    Ok((known.filter(&kept)?, new))
}

/// Cast a mapping, without adding unused categories to a Categorical `s` or skipping validation
/// of other values.
fn cast_replacements(
    s: &Series,
    old: Series,
    new: Series,
    new_dtype: Option<&DataType>,
    options: CastOptions,
) -> PolarsResult<(Series, Series)> {
    let old = if cast_may_add_categories(old.dtype(), s.dtype()) {
        old
    } else {
        old.strict_cast(s.dtype())?
    };
    polars_ensure!(
        old.n_unique()? == old.len(),
        InvalidOperation: "`old` input for `replace` must not contain duplicates"
    );
    let cast_new = |new: Series| match new_dtype {
        Some(dtype) => new.cast_with_options(dtype, options),
        None => Ok(new),
    };
    // Cast (and so validate) every replacement, unless that may add categories: then only the
    // replacements kept are cast, and a single one only if a key is left.
    let may_add = new_dtype.is_some_and(|dt| cast_may_add_categories(new.dtype(), dt));
    let new = if may_add { new } else { cast_new(new)? };
    #[cfg(feature = "dtype-categorical")]
    let (old, new) = if s.dtype().is_categorical() {
        prune_replacements(s, old, new, may_add)?
    } else {
        (old, new)
    };
    if !may_add {
        return Ok((old, new));
    }
    let new = if old.is_empty() { new.clear() } else { new };
    Ok((old, cast_new(new)?))
}

/// Dispatches between a single replacement and a join. An absent default means strict mode.
fn replace_values(
    s: &Series,
    old: Series,
    new: Series,
    default: Option<&Series>,
) -> PolarsResult<Series> {
    if old.is_empty() && new.is_empty() {
        return replace_no_matches(s, new, default);
    }
    if new.len() == 1 {
        let mask = get_replacement_mask(s, &old)?;
        if let Some(default) = default {
            return zip_with_default(&new, &mask, default);
        }
        ensure_all_replaced(mask.num_trues(), s, old.has_nulls())?;
        if !mask.has_nulls() {
            return Ok(new.new_from_index(0, s.len()));
        }
        let nulls = Series::full_null(new.name().clone(), 1, new.dtype());
        return zip_with_default(&new, &mask, &nulls);
    }

    let old_has_null = old.has_nulls();
    let add_mask = new.has_nulls();
    let joined = join_replacer(s, old, new, add_mask)?;
    let replaced = joined[VALUE.as_str()].as_materialized_series();
    if !replaced.has_nulls() {
        return Ok(replaced.clone());
    }
    let mask = if add_mask {
        joined[MATCHED.as_str()].bool()?
    } else {
        &replaced.is_not_null()
    };
    if let Some(default) = default {
        zip_with_default(replaced, mask, default)
    } else {
        ensure_all_replaced(mask.num_trues(), s, old_has_null)?;
        Ok(replaced.clone())
    }
}

/// Keep the replacement dtype for empty input; otherwise even an unused replacement can coerce
/// the default (notably for partial list and decimal dtypes).
fn replace_no_matches(s: &Series, new: Series, default: Option<&Series>) -> PolarsResult<Series> {
    if s.is_empty() {
        return Ok(new);
    }
    if let Some(default) = default {
        let default = if cast_may_add_categories(default.dtype(), new.dtype()) {
            default.cast(new.dtype())?
        } else {
            coerce_lhs_rhs(&new, default)?.1.into_owned()
        };
        return default.broadcast_owned_to(s.len());
    }
    ensure_all_replaced(0, s, false)?;
    Ok(Series::full_null(new.name().clone(), s.len(), new.dtype()))
}

/// Takes `new` where `mask` is true, else (false or null) `default`. If that cast could add
/// categories, only the `default` values used are cast to `new`'s dtype.
fn zip_with_default(new: &Series, mask: &BooleanChunked, default: &Series) -> PolarsResult<Series> {
    if new.len() == 1 && default.len() == 1 && new.dtype().contains_list_recursive() {
        let (new, default) = coerce_lhs_rhs(new, default)?;
        // Gather from two values so masked rows do not retain nested list payloads. A gather
        // from one chunk is several times faster than from two.
        let indices = (!mask.fill_null_with_values(false)?).cast(&IDX_DTYPE)?;
        return new
            .into_owned()
            .append(&default)?
            .rechunk()
            .take(indices.idx()?);
    }
    if !cast_may_add_categories(default.dtype(), new.dtype()) {
        return new.zip_with(mask, default);
    }
    if mask.all_kleene() == Some(true) {
        return Ok(new.broadcast_to(mask.len())?.into_owned());
    }
    let used = if default.len() > 1 {
        &Series::full_null(default.name().clone(), 1, default.dtype()).zip_with(mask, default)?
    } else {
        default
    };
    new.zip_with(mask, &used.cast(new.dtype())?)
}

/// Get a boolean mask of which values in the original Series will be replaced.
///
/// Null values propagate unless `old` explicitly contains a null key.
fn get_replacement_mask(s: &Series, old: &Series) -> PolarsResult<BooleanChunked> {
    if old.len() == 1 && old.has_nulls() {
        // Fast path for when users are using `replace(None, ...)` instead of `fill_null`.
        Ok(s.is_null())
    } else if old.len() == 1 {
        Ok(s.equal(old)?)
    } else {
        is_in(s, &old.implode()?.into_series(), old.has_nulls())
    }
}

fn join_replacer(s: &Series, old: Series, new: Series, mask: bool) -> PolarsResult<DataFrame> {
    let len = old.len();
    let mut cols = vec![old.with_name(KEY).into(), new.with_name(VALUE).into()];
    if mask {
        cols.push(Column::new_scalar(MATCHED, true.into(), len));
    }
    let replacer = DataFrame::new(len, cols)?;
    let input = s.clone().with_name(KEY).into_frame();
    let args = JoinArgs {
        how: JoinType::Left,
        nulls_equal: true,
        ..Default::default()
    };
    input.join(&replacer, [KEY], [KEY], args, None)
}

/// Ensure that all values were replaced.
fn ensure_all_replaced(num_replaced: usize, s: &Series, old_has_null: bool) -> PolarsResult<()> {
    let expected_nulls = if old_has_null { 0 } else { s.null_count() };
    polars_ensure!(
        num_replaced == s.len() - expected_nulls,
        InvalidOperation: "incomplete mapping specified for `replace_strict`\n\nHint: Pass a `default` value to set unmapped values."
    );
    Ok(())
}
