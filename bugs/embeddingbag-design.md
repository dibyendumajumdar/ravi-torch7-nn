# Reject invalid first offsets in nn.EmbeddingBag

Proposed fix for [issue #2](https://github.com/dibyendumajumdar/ravi-torch7-nn/issues/2).

For table input, [the documented contract](../doc/simple.md#nn.EmbeddingBag)
requires the first bag to start at position 1. Check that requirement in
both forward and parameter-gradient accumulation. Keep the 2D tensor path
and valid empty bags unchanged.

## Reproducer

This variation on the issue exercises backward independently. The caller
changes an offset after a valid pass. The two protected calls let us see
both results even after the fix.

```lua
require 'nn'
local m = nn.EmbeddingBag(3, 1, 'sum')
local ids = torch.LongTensor{1, 2, 3}
local input = {ids, torch.LongTensor{1}}
local g = torch.DoubleTensor{{1}}
m:zeroGradParameters()
m:forward(input)
m:backward(input, g)
m:zeroGradParameters()

input[2][1] = 2
local ok, err = pcall(function() m:backward(input, g) end)
print(ok, err, m.gradWeight[1][1])
print(pcall(function() m:forward(input) end))
```

On Debian under WSL with Ravi, using an installed EmbeddingBag.lua identical
to revision `bc70415`, the first print gave `true nil 1.0` and the second
gave `true`. Both calls should fail with `first offset must be 1`. The first
weight gradient should remain zero.

## Cause

In [EmbeddingBag.lua](../EmbeddingBag.lua), `bags` checks the bounds of each
bag but accepts a first offset of 2. For three indices, only rows 2 and 3
of `self._grad` are then written. Resizing a reused buffer leaves the old
first row intact. `zeroGradParameters()` clears the weight gradients, while
the scratch buffer still holds the previous contribution. LookupTable
accumulates all three rows, including that stale value.

Clearing the scratch buffer would still accept malformed input and silently
skip part of the sequence in forward. Reject it before doing either operation.

## Proposed change

Move the existing 1D shape assertion from `updateOutput` to the beginning
of the shared `bags(indices, offsets)` helper. Immediately after that check,
validate the first position before building the list.

```lua
assert(indices:dim() == 1 and offsets:dim() == 1, 'indices and offsets must be 1D')
assert(offsets:nElement() > 0 and offsets[1] == 1, 'first offset must be 1')
```

The short circuit avoids indexing a missing first entry. A missing offset
list is distinct from an empty bag represented by equal consecutive offsets
or a final offset of `indices:nElement() + 1`. Keep the existing per-bag
bounds checks, including their allowance for zero length. With a first
position of 1, consecutive boundaries cover every index once, even when
some bags contain no indices.

In each table-input branch, compute `local list = bags(indices, offsets)`
immediately after unpacking the two tensors, then iterate over `ipairs(list)`.

* In `updateOutput`, validate before calling the lookup or resizing and
  clearing the output.
* In `accGradParameters`, validate before resizing or filling `self._grad`
  and before calling the lookup. The existing lazy allocation of the empty
  scratch tensor can stay in place. Recompute the list on each call since
  the caller can change offsets or call this method directly.

[Module:backward](../Module.lua) calls `updateGradInput` and then
`accGradParameters`. The former returns the existing placeholder because
indices have no gradient. It does not consume offsets. No extra traversal
there is needed. Each consuming method builds its list once, as before.
No new buffer clearing, copying or changes to LookupTable are needed.

## Regression plan

Add focused tests beside `nntest.EmbeddingBag` in [test.lua](../test.lua).
Run them in both sum and mean modes.

1. With indices `{1, 2, 3}`, require the message `first offset must be 1`
   for first offsets 0, -1, 2 and 4. The last case is valid as a trailing
   boundary but invalid as the first one. Check forward, backward and direct
   `accGradParameters` separately, using a one-row upstream gradient.
2. Warm the buffer as in the reproducer. Change the offset in place after
   the valid pass. Verify that rejected calls leave the last valid output
   and all weight gradients unchanged. Check both cleared gradients and a
   saved nonzero gradient to catch accidental clearing on rejection.
3. Reuse the same module after rejection. Set the three scalar embedding
   weights to 1, 2 and 3, clear parameter gradients and use offsets
   `{1, 1, 3, 4}` with upstream values `{9, 4, 3, 8}`. The first and last
   bags are empty. The following results were verified on the original code.

   | Mode | Output column | Weight gradient column |
   | --- | --- | --- |
   | sum | 0, 3, 3, 0 | 4, 4, 3 |
   | mean | 0, 1.5, 3, 0 | 2, 2, 3 |

4. Confirm the rejection tests fail before the change. Afterwards run the
   focused cases, the existing EmbeddingBag tests and the full nn suite on
   Windows and Debian under WSL with Lua 5.5, Ravi interpreted and Ravi JIT auto.