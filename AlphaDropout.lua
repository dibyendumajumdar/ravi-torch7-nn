local AlphaDropout, parent = torch.class('nn.AlphaDropout', 'nn.Module')

--[[
   Dropout for networks that use nn.SELU (torch.nn.AlphaDropout of PyTorch).
   An element is dropped with probability p. A dropped element is set to the negative
   saturation value of SELU instead of 0, and the output is then scaled and shifted so
   that an input with mean 0 and standard deviation 1 keeps them.
   See "Self-Normalizing Neural Networks", https://arxiv.org/abs/1706.02515
--]]

local ALPHA = -1.7580993408473766

function AlphaDropout:__init(p)
   parent.__init(self)
   self.p = p or 0.5
   if self.p >= 1 or self.p < 0 then
      error('<AlphaDropout> illegal percentage, must be 0 <= p < 1')
   end
   self.train = true
   self.noise = torch.Tensor()
end

function AlphaDropout:updateOutput(input)
   self.output:resizeAs(input):copy(input)
   if self.train and self.p > 0 then
      local keep = 1 - self.p
      local a = (keep + ALPHA * ALPHA * keep * (1 - keep)) ^ (-0.5)
      local b = -a * ALPHA * (1 - keep)
      -- noise is 1 for the elements that are kept
      self.noise:resizeAs(input):bernoulli(keep)
      -- a * (x * noise + ALPHA * (1 - noise)) + b
      self.output:add(-ALPHA):cmul(self.noise):mul(a):add(a * ALPHA + b)
      self.a = a
   end
   return self.output
end

function AlphaDropout:updateGradInput(input, gradOutput)
   self.gradInput:resizeAs(gradOutput):copy(gradOutput)
   if self.train and self.p > 0 then
      self.gradInput:cmul(self.noise):mul(self.a)
   end
   return self.gradInput
end

function AlphaDropout:__tostring__()
   return string.format('%s(%f)', torch.type(self), self.p)
end

function AlphaDropout:clearState()
   if self.noise then
      self.noise:set()
   end
   return parent.clearState(self)
end
