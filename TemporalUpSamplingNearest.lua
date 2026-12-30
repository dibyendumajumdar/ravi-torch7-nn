local TemporalUpSamplingNearest, parent = torch.class('nn.TemporalUpSamplingNearest', 'nn.Module')

--[[
Up-samples the last dimension of a 2D (planes x width) or 3D (batch x planes x width)
input by a whole number, repeating each element.

owidth = width * scale_factor
--]]

function TemporalUpSamplingNearest:__init(scale)
   parent.__init(self)
   self.scale_factor = scale
   if self.scale_factor < 1 then
      error('scale_factor must be greater than 1')
   end
   if math.floor(self.scale_factor) ~= self.scale_factor then
      error('scale_factor must be integer')
   end
end

function TemporalUpSamplingNearest:updateOutput(input)
   if input:dim() ~= 2 and input:dim() ~= 3 then
      error('TemporalUpSamplingNearest only supports 2D or 3D tensors')
   end
   local was2D = input:dim() == 2
   if was2D then
      input = input:view(1, input:size(1), input:size(2))
   end
   input.THNN.TemporalUpSamplingNearest_updateOutput(
      input,
      self.output,
      self.scale_factor
   )
   if was2D then
      self.output = self.output:squeeze(1)
   end
   return self.output
end

function TemporalUpSamplingNearest:updateGradInput(input, gradOutput)
   -- the C code only accepts a 3D gradOutput
   local was2D = input:dim() == 2
   if was2D then
      input = input:view(1, input:size(1), input:size(2))
      gradOutput = gradOutput:view(1, gradOutput:size(1), gradOutput:size(2))
   end
   self.gradInput:resizeAs(input)
   input.THNN.TemporalUpSamplingNearest_updateGradInput(
      input,
      gradOutput,
      self.gradInput,
      self.scale_factor
   )
   if was2D then
      self.gradInput = self.gradInput:squeeze(1)
   end
   return self.gradInput
end

function TemporalUpSamplingNearest:__tostring__()
   return torch.type(self) .. string.format('(%d)', self.scale_factor)
end
