local SoftMax, parent = torch.class('nn.SoftMax', 'nn.Module')

-- dim: the dimension to normalise over. When it is not given the layer does what it always
-- did: dimension 1 for a 1D or 3D input, dimension 2 otherwise.
function SoftMax:__init(dim)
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

function SoftMax:updateOutput(input)
   input.THNN.SoftMax_updateOutput(
      input,
      self.output,
      cdim(self, input)
   )
   return self.output
end

function SoftMax:updateGradInput(input, gradOutput)
   input.THNN.SoftMax_updateGradInput(
      input,
      gradOutput,
      self.gradInput,
      self.output,
      cdim(self, input)
   )
   return self.gradInput
end
