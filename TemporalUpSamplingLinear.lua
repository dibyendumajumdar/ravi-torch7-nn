local TemporalUpSamplingLinear, parent = torch.class('nn.TemporalUpSamplingLinear', 'nn.Module')

--[[
Up-samples the last dimension of a 2D (planes x width) or 3D (batch x planes x width)
input with linear interpolation.

nn.TemporalUpSamplingLinear(scale)       owidth = width * scale
nn.TemporalUpSamplingLinear({owidth=W})  owidth = W

By default the first and last elements of input and output are lined up, as in
nn.SpatialUpSamplingBilinear. Set the field alignCorners to false to line up the
outer edges instead.
--]]

function TemporalUpSamplingLinear:__init(params)
   parent.__init(self)
   if torch.type(params) == 'table' then
      self.owidth = params.owidth
      assert(self.owidth, 'the owidth parameter is required')
   else
      self.scale_factor = params
      if self.scale_factor < 1 then
         error('scale_factor must be greater than 1')
      end
      if math.floor(self.scale_factor) ~= self.scale_factor then
         error('scale_factor must be integer')
      end
   end
end

local function outputWidth(self, input)
   return self.owidth or input:size(input:dim()) * self.scale_factor
end

function TemporalUpSamplingLinear:updateOutput(input)
   assert(input:dim() == 2 or input:dim() == 3,
      'TemporalUpSamplingLinear only supports 2D or 3D tensors')
   local was2D = input:dim() == 2
   if was2D then
      input = input:view(1, input:size(1), input:size(2))
   end
   input.THNN.TemporalUpSamplingLinear_updateOutput(
      input,
      self.output,
      outputWidth(self, input),
      self.alignCorners ~= false
   )
   if was2D then
      self.output = self.output:squeeze(1)
   end
   return self.output
end

function TemporalUpSamplingLinear:updateGradInput(input, gradOutput)
   assert(input:dim() == 2 or input:dim() == 3,
      'TemporalUpSamplingLinear only supports 2D or 3D tensors')
   assert(input:dim() == gradOutput:dim(), 'input and gradOutput should be of same dimension')
   local was2D = input:dim() == 2
   if was2D then
      input = input:view(1, input:size(1), input:size(2))
      gradOutput = gradOutput:view(1, gradOutput:size(1), gradOutput:size(2))
   end
   input.THNN.TemporalUpSamplingLinear_updateGradInput(
      gradOutput,
      self.gradInput,
      input:size(1),
      input:size(2),
      input:size(3),
      outputWidth(self, input),
      self.alignCorners ~= false
   )
   if was2D then
      self.gradInput = self.gradInput:squeeze(1)
   end
   return self.gradInput
end

function TemporalUpSamplingLinear:__tostring__()
   if self.owidth then
      return torch.type(self) .. string.format('(owidth=%d)', self.owidth)
   end
   return torch.type(self) .. string.format('(%d)', self.scale_factor)
end
