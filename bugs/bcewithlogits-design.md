# Preserve small positive losses in BCEWithLogitsCriterion

Proposed fix for [issue #3](https://github.com/dibyendumajumdar/ravi-torch7-nn/issues/3).
Limit the change to the elementwise calculation in
[updateOutput](../BCEWithLogitsCriterion.lua). For finite logits and binary
targets, the losses for (x, 1) and (-x, 0) should agree. In particular,
a representable positive loss at x = 40 must survive the calculation.

## Reproducer

```lua
require 'nn'
for _, kind in ipairs{'torch.FloatTensor', 'torch.DoubleTensor'} do
   local c = nn.BCEWithLogitsCriterion():type(kind)
   c.reduce = false
   local x = torch.Tensor{40, -40}:type(kind)
   local t = torch.Tensor{1, 0}:type(kind)
   local y = c:forward(x, t)
   print(kind, y[1], y[2])
end
```

At revision `a8a9cd5`, Windows Lua 5.5 and Ravi gave the following results.
The last column comes from evaluating the proposed expression separately
with the same tensors.

| Type | Current (40, 1) | Current (-40, 0) | Proposed, both entries |
| --- | ---: | ---: | ---: |
| FloatTensor | 0 | 4.24835413e-18 | 4.24835413e-18 |
| DoubleTensor | 0 | 4.248354255291589e-18 | 4.248354255291589e-18 |

## Cause

Let r = log1p(exp(-abs(x))). The current code evaluates
`(r + max(x, 0)) - x*t`. At x = 40 the addition rounds to 40 in both
types, even though r alone is representable. Subtracting 40 then gives
zero. At x = -40 and t = 0 the linear terms are both zero, so r survives.

The existing test at magnitude 800 checks a batch mean dominated by two
large losses. The small terms there also underflow in double precision.
That test cannot detect the loss of precision at 40.

## Proposed change

After assigning `local loss = self.output_tensor`, replace the three
arithmetic statements and their comment with the following calculation.

```lua
-- Combine the linear terms before adding the small logarithmic term.
local linear = torch.cmax(input, 0)
linear:addcmul(-1, input, target)
loss:resizeAs(input):copy(input):abs():mul(-1):exp():log1p()
loss:add(linear)
```

For positive x and t = 1 the linear contribution is now exactly zero
before the final addition. Retain `log1p` because forming 1 + exp(-40)
explicitly would round to 1. The formula also applies to fractional targets.

The existing `torch.cmax` call produces a fresh tensor. Use it for the
linear contribution in place, keeping the same number of tensor operations
and requiring no additional full-size temporary. Keep the reusable output
buffer, input and target handling, weight expansion and reduction code
unchanged. The mean still divides by the element count. Leave
`updateGradInput` unchanged. Precision of the separate sigmoid derivative
and special handling of infinite logits are outside this forward-loss issue.

## Regression plan

Add a focused test beside `nntest.BCEWithLogitsCriterion` in
[test.lua](../test.lua). Exercise both types using a criterion, inputs,
targets and weights of the same type.

1. Check the issue's two single-element calls with default reduction and
   the unreduced pair above. Require each result to be positive and compare
   each with the independent reference `r = 4.248354255291589e-18`.
   Use `math.abs(actual / expected - 1) <= tol` with 1e-6 for float and
   1e-12 for double. Check symmetry too. An absolute tolerance alone could
   accept zero, and symmetry alone could accept two zeros.
2. Use two rows of logits `{{40, -40}, {-40, 40}}` with matching targets
   `{{1, 0}, {0, 1}}`. Every unweighted entry should equal r. Test the
   following weight cases in unreduced, summed and averaged modes. Compare
   each entry and scalar using the same relative check.

   | Weights | Unreduced multiples of r | Sum | Mean |
   | --- | --- | --- | --- |
   | None | {{1, 1}, {1, 1}} | 4r | r |
   | {2, 3} | {{2, 3}, {2, 3}} | 10r | 2.5r |
   | {{1, 2}, {3, 4}} | {{1, 2}, {3, 4}} | 10r | 2.5r |

3. Check a nonzero linear contribution with logits {2, -2} and targets
   {0.25, 0.75}. Both losses should equal `1.5 + math.log(1 + math.exp(-2))`.
   Verify that forward leaves inputs, targets and weights unchanged.
4. Confirm the precision cases fail before the change. After the fix run
   the focused tests, existing criterion and Jacobian checks, and the full
   nn suite on Windows and Debian under WSL with Lua 5.5, Ravi interpreted
   and Ravi JIT auto.