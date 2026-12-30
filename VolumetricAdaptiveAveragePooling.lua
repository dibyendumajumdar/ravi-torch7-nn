local VolumetricAdaptiveAveragePooling, parent = torch.class('nn.VolumetricAdaptiveAveragePooling', 'nn.Module')

-- Average pooling of a 4D (planes x time x height x width) or 5D (with batch) input
-- to an output of T x H x W, whatever the size of the input.
function VolumetricAdaptiveAveragePooling:__init(T, W, H)
   parent.__init(self)
   self.T = T
   self.W = W
   self.H = H
end

function VolumetricAdaptiveAveragePooling:updateOutput(input)
   input.THNN.VolumetricAdaptiveAveragePooling_updateOutput(
      input,
      self.output,
      self.T, self.W, self.H
   )
   return self.output
end

function VolumetricAdaptiveAveragePooling:updateGradInput(input, gradOutput)
   input.THNN.VolumetricAdaptiveAveragePooling_updateGradInput(
      input,
      gradOutput,
      self.gradInput
   )
   return self.gradInput
end

function VolumetricAdaptiveAveragePooling:__tostring__()
   return torch.type(self) .. string.format('(%dx%dx%d)', self.T, self.W, self.H)
end
