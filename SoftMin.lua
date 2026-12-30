local SoftMin, parent = torch.class('nn.SoftMin', 'nn.Module')

-- dim: the dimension to normalise over. When it is not given: dimension 1 for a 1D or 3D
-- input, dimension 2 otherwise, as before.
function SoftMin:__init(dim)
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

function SoftMin:updateOutput(input)
   self.mininput = self.mininput or input.new()
   self.mininput:resizeAs(input):copy(input):mul(-1)
   input.THNN.SoftMax_updateOutput(
      self.mininput,
      self.output,
      cdim(self, input)
   )
   return self.output
end

function SoftMin:updateGradInput(input, gradOutput)
   self.mininput = self.mininput or input.new()
   self.mininput:resizeAs(input):copy(input):mul(-1)

   input.THNN.SoftMax_updateGradInput(
      self.mininput,
      gradOutput,
      self.gradInput,
      self.output,
      cdim(self, input)
   )

   self.gradInput:mul(-1)
   return self.gradInput
end

function SoftMin:clearState()
   if self.mininput then self.mininput:set() end
   return parent.clearState(self)
end
