# VolumetricFractionalMaxPooling_Ratio can fail its Jacobian check near tied maxima

At 282346e the test in `test.lua` fixes pooling regions but a numerical
perturbation can still change which element wins a window.

```lua
require 'nn'
torch.manualSeed(1)
local m = nn.VolumetricFractionalMaxPooling(3,3,3,.6,.6,.6):fixPoolingRegions()
local x = torch.DoubleTensor(1,8,8,8):zero()
m:forward(x)
for _, h in ipairs{1e-6, 1e-7} do
   torch.manualSeed(9299)
   print(h, nn.Jacobian.testJacobian(m, x, nil, nil, h))
end
```

**Actual** At the default step the maximum error is about 0.05822, above
the 1e-5 tolerance. At 1e-7 the error is about 5.84e-10. Two candidates
are only 8.84e-7 apart. The central difference crosses a change of winner.

**Expected** The test should compare derivatives within a region where
the winner is fixed for every window.

**Proposed fix** Fill the input with a scaled random permutation. Use
the existing forward and backward Jacobian routines directly because
`testJacobian` overwrites the input. Preserve the step, tolerance, random
sizes, output shape checks and pooling implementation.

**Acceptance** The ratio test passes for batched and unbatched inputs,
including the example geometry, without retrying or relaxing the tolerance.