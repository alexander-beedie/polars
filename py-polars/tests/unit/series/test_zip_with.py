import pytest

import polars as pl
from polars.exceptions import ShapeError
from polars.testing import assert_series_equal


def test_zip_with_all_true_mask() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5, 6])
    mask = pl.Series([True, True, True])

    result = s1.zip_with(mask, s2)
    assert_series_equal(result, s1)


def test_zip_with_all_false_mask() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5, 6])
    mask = pl.Series([False, False, False])

    result = s1.zip_with(mask, s2)
    assert_series_equal(result, s2)


def test_zip_with_mixed_mask() -> None:
    s1 = pl.Series([1, 2, 3, 4, 5])
    s2 = pl.Series([5, 4, 3, 2, 1])
    mask = pl.Series([True, False, True, False, True])

    result = s1.zip_with(mask, s2)
    expected = pl.Series([1, 4, 3, 2, 5])
    assert_series_equal(result, expected)


def test_zip_with_series_comparison() -> None:
    s1 = pl.Series([1, 2, 3, 4, 5])
    s2 = pl.Series([5, 4, 3, 2, 1])

    result = s1.zip_with(s1 < s2, s2)
    expected = pl.Series([1, 2, 3, 2, 1])
    assert_series_equal(result, expected)


def test_zip_with_null_values() -> None:
    s1 = pl.Series([1, None, 3, 4])
    s2 = pl.Series([5, 6, None, 8])
    mask = pl.Series([True, True, False, False])

    result = s1.zip_with(mask, s2)
    expected = pl.Series([1, None, None, 8])
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("s1", "mask", "s2"),
    [
        (pl.Series([1, 2, 3]), pl.Series([True, False, True]), pl.Series([4, 5])),
        # A struct without fields has no field zips to check the lengths.
        (pl.Series([{}] * 3), pl.Series([True, False, True]), pl.Series([{}] * 2)),
        # A unit-length mask selects a whole side.
        (pl.Series([{"a": 1}] * 3), pl.Series([True]), pl.Series([{"a": 2}] * 2)),
        # Aligning multi-chunk inputs assumes equal lengths.
        (
            pl.Series([{"a": 1}] * 3),
            pl.concat([pl.Series([True])] * 2, rechunk=False),
            pl.Series([{"a": 2}] * 3),
        ),
        (
            pl.Series([None], dtype=pl.List(pl.Int64)),
            pl.Series([True] * 3),
            pl.Series([[1], [2]]),
        ),
        # A `Null` zip has no values to check.
        (pl.Series([None] * 3), pl.Series([], dtype=pl.Boolean), pl.Series([None] * 2)),
    ],
    ids=[
        "int",
        "struct-no-fields",
        "unit-mask",
        "multi-chunk-mask",
        "nested-null-shape",
        "null-empty-mask",
    ],
)
def test_zip_with_length_mismatch(
    s1: pl.Series, mask: pl.Series, s2: pl.Series
) -> None:
    with pytest.raises(ShapeError):
        s1.zip_with(mask, s2)


def test_zip_with_bad_input_type() -> None:
    s1 = pl.Series([1, 2, 3])
    s2 = pl.Series([4, 5, 6])
    mask = pl.Series([True, False, True])

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'Series'.* not 'DataFrame'",
    ):
        s1.zip_with(mask, pl.DataFrame(s2))  # type: ignore[arg-type]

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'Series'.* not 'LazyFrame'",
    ):
        s1.zip_with(mask, pl.DataFrame(s2).lazy())  # type: ignore[arg-type]

    class DummySeriesSubclass(pl.Series):
        pass

    s1 = DummySeriesSubclass(s1)
    s2 = DummySeriesSubclass(s2)
    mask = DummySeriesSubclass(mask)

    s1.zip_with(mask, s2)


@pytest.mark.parametrize("right", ["some", "none", "full", "split"])
@pytest.mark.parametrize("left", ["some", "none", "full", "split"])
def test_zip_with_struct_multi_chunk_mask(left: str, right: str) -> None:
    dtype = pl.Struct({"a": pl.Int64, "b": pl.Int64, "c": pl.Null})
    full = pl.Series([{"a": 1, "b": 1}, None, {"a": 3}, {"a": 4, "b": 4}], dtype=dtype)
    sides = {
        "some": pl.Series([{"a": 9}], dtype=dtype),
        "none": pl.Series([None], dtype=dtype),
        "full": full,
        "split": pl.concat([full[:3], full[3:]], rechunk=False),
    }
    mask = pl.concat([pl.Series([True]), pl.Series([None, False, True])], rechunk=False)
    s1, s2 = sides[left], sides[right]
    result = s1.zip_with(mask, s2)

    lhs, rhs = (s if s.len() > 1 else s.new_from_index(0, 4) for s in (s1, s2))
    expected = [x if m else y for x, y, m in zip(lhs, rhs, mask, strict=True)]
    assert result.to_list() == expected
    # `b` is null in both unit-length sides and `c` is a `Null` field: neither may make
    # the struct rechunk its other fields.
    assert result.n_chunks() == 2


@pytest.mark.parametrize(
    ("item_dtype", "item"),
    [
        (pl.List(pl.Int64), list(range(1024))),
        (pl.Array(pl.List(pl.Int64), 1), [list(range(1024))]),
        (pl.Array(pl.String, 1), ["x" * 16384]),
        (pl.String, "x" * 16384),
        (pl.Binary, b"x" * 16384),
    ],
    ids=["list", "array-list", "array-string", "string", "binary"],
)
@pytest.mark.parametrize("full_length", [False, True])
@pytest.mark.parametrize("value_on_left", [True, False])
def test_zip_with_sparse_scalar_nested(
    item_dtype: pl.DataType, item: object, full_length: bool, value_on_left: bool
) -> None:
    some = pl.Series([{"items": item}], dtype=pl.Struct({"items": item_dtype}))
    null = pl.Series([{"items": None}], dtype=some.dtype)
    mask = pl.concat(
        [
            pl.Series([True, True] if value_on_left else [False, None]),
            pl.Series([value_on_left] * 2 + [not value_on_left] * 60),
        ],
        rechunk=False,
    )
    scalar_size = some.estimated_size()
    if full_length:
        some = some.new_from_index(0, mask.len())
    left, right = (some, null) if value_on_left else (null, some)

    result = left.zip_with(mask, right)
    assert result.to_list() == [{"items": item}] * 4 + [{"items": None}] * 60
    assert result.n_chunks() == 2
    field = result.struct.field("items")
    assert field.estimated_size() < 5 * scalar_size
    chunks = field.get_chunks()
    if isinstance(item, (str, bytes)):
        compat = pl.CompatLevel.newest()
        buffers = [c.to_arrow(compat_level=compat).buffers()[2] for c in chunks]
        assert buffers[0].address == buffers[1].address
        if full_length:
            original = some.struct.field("items").to_arrow(compat_level=compat)
            assert buffers[0].address == original.buffers()[2].address
        assert field.to_arrow().buffers()[2].size == 4 * len(item)
    elif full_length and item_dtype == pl.List(pl.Int64):
        original = some.struct.field("items").to_arrow().values.buffers()[1]
        assert chunks[0].to_arrow().values.buffers()[1].address == original.address


@pytest.mark.parametrize("last", [None, []])
def test_zip_with_nested_null_preserves_children(last: list[int] | None) -> None:
    source = pl.Series("x", [list(range(1024))] * 7 + [last])
    mask = source.list.len() > 0
    result = source.zip_with(mask, pl.Series([None], dtype=source.dtype))
    assert result.to_list() == [list(range(1024))] * 7 + [None]
    source_buffer = source.to_arrow().values.buffers()[1]
    result_buffer = result.to_arrow().values.buffers()[1]
    assert result_buffer.address == source_buffer.address


@pytest.mark.parametrize("cut", [2, 3])
@pytest.mark.parametrize("fallback", [[None], [None] * 64, ["z" * 64], ["ok"]])
def test_zip_with_sparse_contiguous_views(cut: int, fallback: list[str | None]) -> None:
    pa = pytest.importorskip("pyarrow")
    values = [f"{i:04d}" + "x" * 60 for i in range(64)]
    source = pl.from_arrow(pa.array(values))
    mask = pl.Series([True, True] + [False] * 62)
    mask = mask[:cut].append(mask[cut:])
    result = source.zip_with(mask, pl.Series(fallback, dtype=pl.String))
    assert result.to_list() == values[:2] + [fallback[0]] * 62
    compat = pl.CompatLevel.newest()
    chunks = result.get_chunks()
    buffers = [
        b for c in chunks for b in c.to_arrow(compat_level=compat).buffers()[2:] if b
    ]
    assert sum(b.size for b in buffers) <= 256
