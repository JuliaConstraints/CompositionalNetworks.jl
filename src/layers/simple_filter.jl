"""
    SimpleFilter

Mutex input-filter catalogue: identity, unique values, indexed element/indirect
pair, scalar equality/order/predicate filters, and collection membership/nonmembership
or all-target predicate filters. Most selections allocate a new filtered vector;
identity returns the original input. Keywords (`id`, `val`, `vals`, `filter_val`,
`op`) belong to the selected operation. `:filter_id` includes a type-maximum
sentinel for an invalid indirect successor but still requires a valid outer `id`.
No constraint family is decided by this layer alone; access primitives through `fn`.
"""
const SimpleFilter = LayerCore(
    :SimpleFilter,
    true,
    (:(AbstractVector),) => AbstractVector,
    (
        id = :((x) -> identity(x)),
        filter_unique = :((x) -> unique(x)),
        filter_elem = :((x; id) -> [x[id]]),
        filter_op_val = :((x; val, op) -> filter(t -> op(t, val), x)),
        filter_id = :(
            (x; id) -> [x[id], 0 < x[id] <= length(x) ? -x[x[id]] : typemax(eltype(x))]
        ),
        filter_equal_val = :((x; val) -> filter(t -> t == val, x)),
        filter_ge_val = :((x; val) -> filter(t -> t >= val, x)),
        filter_great_val = :((x; val) -> filter(t -> t > val, x)),
        filter_less_val = :((x; val) -> filter(t -> t < val, x)),
        filter_le_val = :((x; val) -> filter(t -> t <= val, x)),
        filter_ne_val = :((x; val) -> filter(t -> t != val, x)),
        filter_equal_filter_val = :(
            (x; filter_val) -> filter(t -> t == filter_val, x)
        ),
        filter_op_vals = :((x; vals, op) -> filter(t -> prod(op.(t, vals)), x)),
        filter_equal_vals = :((x; vals) -> filter(t -> t in vals, x)),
        filter_ne_vals = :((x; vals) -> filter(t -> !(t in vals), x)),
    ),
)
