local LogSoftMax, parent = torch.class('nn.LogSoftMax', 'nn.Module')

-- dim: the dimension to normalise over. When it is not given the layer does what it always
-- did: dimension 1 for a 1D or 3D input, dimension 2 otherwise.
function LogSoftMax:__init(dim)
   parent.__init(self)
   self.dim = dim
end

local function cdim(self, input)
   local dim = self.dim
   if dim == nil then
      local n = input:dim()
      return (n == 1 or n == 3) and 0 or 1
   end
   assert(dim >= 1 and dim <= input:dim(), 'dim out of range')
   return dim - 1
end

function LogSoftMax:updateOutput(input)
   input.THNN.LogSoftMax_updateOutput(
      input,
      self.output,
      cdim(self, input)
   )
   return self.output
end

function LogSoftMax:updateGradInput(input, gradOutput)
   input.THNN.LogSoftMax_updateGradInput(
      input,
      gradOutput,
      self.gradInput,
      self.output,
      cdim(self, input)
   )
   return self.gradInput
end
