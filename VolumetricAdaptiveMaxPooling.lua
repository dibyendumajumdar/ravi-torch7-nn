local VolumetricAdaptiveMaxPooling, parent = torch.class('nn.VolumetricAdaptiveMaxPooling', 'nn.Module')

-- Max pooling of a 4D (planes x time x height x width) or 5D (with batch) input
-- to an output of T x H x W, whatever the size of the input.
function VolumetricAdaptiveMaxPooling:__init(T, W, H)
   parent.__init(self)
   self.T = T
   self.W = W
   self.H = H
end

function VolumetricAdaptiveMaxPooling:updateOutput(input)
   self.indices = self.indices or torch.LongTensor()
   self.indices = self.indices:long()
   input.THNN.VolumetricAdaptiveMaxPooling_updateOutput(
      input,
      self.output,
      self.indices,
      self.T, self.W, self.H
   )
   return self.output
end

function VolumetricAdaptiveMaxPooling:updateGradInput(input, gradOutput)
   input.THNN.VolumetricAdaptiveMaxPooling_updateGradInput(
      input,
      gradOutput,
      self.gradInput,
      self.indices
   )
   return self.gradInput
end

function VolumetricAdaptiveMaxPooling:clearState()
   if self.indices then
      self.indices:set()
   end
   return parent.clearState(self)
end

function VolumetricAdaptiveMaxPooling:__tostring__()
   return torch.type(self) .. string.format('(%dx%dx%d)', self.T, self.W, self.H)
end
