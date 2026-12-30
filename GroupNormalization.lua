local GroupNormalization, parent = torch.class('nn.GroupNormalization', 'nn.Module')

--[[
   Group Normalization (torch.nn.GroupNorm of PyTorch), https://arxiv.org/abs/1803.08494

   nn.GroupNormalization(nGroups, nChannels [, eps] [, affine])

   The input is batch x nChannels x ... (any number of further dimensions). The channels
   are split into nGroups groups, and each group of each sample is normalised to mean 0
   and standard deviation 1 over its channels and positions. The statistics are those of
   the input in training and in evaluation: there are no running averages, and the result
   does not depend on the batch size.

   With affine (the default) each channel then has a learned weight and bias.
--]]

function GroupNormalization:__init(nGroups, nChannels, eps, affine)
   parent.__init(self)
   assert(nGroups and nChannels, 'usage: nn.GroupNormalization(nGroups, nChannels [, eps] [, affine])')
   assert(nChannels % nGroups == 0, 'the number of channels must be a multiple of the number of groups')
   self.nGroups = nGroups
   self.nChannels = nChannels
   self.eps = eps or 1e-5
   if affine == nil then
      affine = true
   end
   self.affine = affine
   if self.affine then
      self.weight = torch.Tensor(nChannels)
      self.bias = torch.Tensor(nChannels)
      self.gradWeight = torch.Tensor(nChannels)
      self.gradBias = torch.Tensor(nChannels)
      self:reset()
   end
end

function GroupNormalization:reset()
   if self.weight then
      self.weight:fill(1)
      self.bias:zero()
   end
end

function GroupNormalization:updateOutput(input)
   assert(input:dim() >= 2, 'input must be batch x nChannels x ...')
   local n, c, g = input:size(1), input:size(2), self.nGroups
   assert(c == self.nChannels, 'wrong number of channels: got ' .. c .. ', expected ' .. self.nChannels)

   local x = input:contiguous():view(n, g, -1)
   local mean = x:mean(3)
   self._normalized = self._normalized or input.new()
   local y = self._normalized
   y:resizeAs(x):copy(x):add(-1, mean:expandAs(x))
   -- the standard deviation of each group, n x g x 1
   self._std = torch.cmul(y, y):mean(3):add(self.eps):sqrt()
   y:cdiv(self._std:expandAs(y))

   self.output:resizeAs(input):copy(y)
   if self.affine then
      local out = self.output:view(n, c, -1)
      out:cmul(self.weight:view(1, c, 1):expandAs(out))
      out:add(self.bias:view(1, c, 1):expandAs(out))
   end
   return self.output
end

function GroupNormalization:updateGradInput(input, gradOutput)
   local n, c, g = input:size(1), input:size(2), self.nGroups
   local y = self._normalized
   assert(y and y:nElement() == input:nElement(), 'call forward before backward')

   local grad = gradOutput:contiguous():view(n, c, -1)
   if self.affine then
      grad = torch.cmul(grad, self.weight:view(1, c, 1):expandAs(grad))
   end
   grad = grad:view(n, g, -1)
   -- dx = (dy - mean(dy) - y * mean(dy * y)) / std
   local dx = torch.cmul(grad, y):mean(3):expandAs(y):clone():cmul(y)
   dx:mul(-1):add(grad):add(-1, grad:mean(3):expandAs(y))
   dx:cdiv(self._std:expandAs(y))
   self.gradInput:resizeAs(input):copy(dx)
   return self.gradInput
end

function GroupNormalization:accGradParameters(input, gradOutput, scale)
   if not self.affine then
      return
   end
   scale = scale or 1
   local n, c = input:size(1), input:size(2)
   local grad = gradOutput:contiguous():view(n, c, -1)
   local y = self._normalized:view(n, c, -1)
   self.gradWeight:add(scale, torch.cmul(grad, y):sum(3):sum(1):view(c))
   self.gradBias:add(scale, grad:sum(3):sum(1):view(c))
end

function GroupNormalization:clearState()
   nn.utils.clear(self, '_normalized', '_std')
   return parent.clearState(self)
end

function GroupNormalization:__tostring__()
   return string.format('%s(%d groups, %d channels, eps=%g, affine=%s)', torch.type(self),
      self.nGroups, self.nChannels, self.eps, tostring(self.affine))
end
