local SpatialLogSoftMax = torch.class('nn.SpatialLogSoftMax', 'nn.Module')

-- THNN counts dimensions from 0: the features are dimension 0 of a 1D or 3D input, 1 otherwise
local function cdim(self, input)
   local n = input:dim()
   return (n == 1 or n == 3) and 0 or 1
end

function SpatialLogSoftMax:updateOutput(input)
   input.THNN.LogSoftMax_updateOutput(
      input,
      self.output,
      cdim(self, input)
   )
   return self.output
end

function SpatialLogSoftMax:updateGradInput(input, gradOutput)
   input.THNN.LogSoftMax_updateGradInput(
      input,
      gradOutput,
      self.gradInput,
      self.output,
      cdim(self, input)
   )
   return self.gradInput
end
