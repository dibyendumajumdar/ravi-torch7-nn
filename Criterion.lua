local Criterion = torch.class('nn.Criterion')

function Criterion:__init()
   self.gradInput = torch.Tensor()
   self.output = 0
end

function Criterion:updateOutput(input, target)
end

function Criterion:forward(input, target)
   return self:updateOutput(input, target)
end

function Criterion:backward(input, target, gradOutput)
   return self:updateGradInput(input, target, gradOutput)
end

-- For the criteria that have a `reduce` field. By default the loss is one number: the sum or
-- the average of the losses of the elements. With `reduce = false` the output is a tensor with
-- the loss of each element (or of each sample, depending on the criterion) and
-- `sizeAverage` is not used.
function Criterion:lossOutput(output_tensor)
   if self.reduce == false then
      return output_tensor
   end
   return output_tensor[1]
end

-- The gradient of the final value with respect to the output of the criterion. When the caller
-- gives none it is 1 for each loss: the gradient of the loss, or of the sum of the losses
-- when `reduce` is false.
function Criterion:lossGradOutput(gradOutput)
   if gradOutput then
      return gradOutput
   end
   self.gradOutput_tensor = self.gradOutput_tensor or self.gradInput.new()
   if self.reduce == false then
      assert(self.output_tensor, 'call forward before backward')
      self.gradOutput_tensor:resizeAs(self.output_tensor):fill(1)
   else
      self.gradOutput_tensor:resize(1):fill(1)
   end
   return self.gradOutput_tensor
end

function Criterion:updateGradInput(input, target)
end

function Criterion:clone()
   local f = torch.MemoryFile("rw"):binary()
   f:writeObject(self)
   f:seek(1)
   local clone = f:readObject()
   f:close()
   return clone
end

function Criterion:type(type, tensorCache)
   assert(type, 'Criterion: must provide a type to convert to')
   -- find all tensors and convert them
   for key,param in pairs(self) do
      self[key] = nn.utils.recursiveType(param, type, tensorCache)
   end
   return self
end

function Criterion:float()
   return self:type('torch.FloatTensor')
end

function Criterion:double()
   return self:type('torch.DoubleTensor')
end

function Criterion:cuda()
   return self:type('torch.CudaTensor')
end

function Criterion:cudaHalf()
   return self:type('torch.CudaHalfTensor')
end

function Criterion:cudaDouble()
   return self:type('torch.CudaDoubleTensor')
end

function Criterion:__call__(input, target)
   self.output = self:forward(input, target)
   self.gradInput = self:backward(input, target)
   return self.output, self.gradInput
end
