local TripletMarginCriterion, parent = torch.class('nn.TripletMarginCriterion', 'nn.Criterion')

--[[
   Triplet loss (torch.nn.TripletMarginLoss of PyTorch).

   nn.TripletMarginCriterion([margin] [, p] [, eps] [, swap] [, sizeAverage])

   The input is a table {anchor, positive, negative} of three batch x size tensors (or three
   1D tensors). For each sample

      loss = max(d(anchor, positive) - d(anchor, negative) + margin, 0)

   where d(a, b) is the p-norm of a - b + eps. Defaults: margin 1, p 2, eps 1e-6.
   With swap, d(anchor, negative) is replaced by d(positive, negative) when that is smaller
   ("Learning shallow convolutional feature descriptors with triplet losses", Balntas et al.).
   The criterion takes no target: forward(input) and backward(input).
   With the field reduce set to false the output is the tensor of the losses of the samples.
--]]

function TripletMarginCriterion:__init(margin, p, eps, swap, sizeAverage)
   parent.__init(self)
   self.margin = margin or 1
   self.p = p or 2
   self.eps = eps or 1e-6
   self.swap = swap or false
   if sizeAverage == nil then sizeAverage = true end
   self.sizeAverage = sizeAverage
   self.gradInput = {}
end

-- d = || a - b + eps ||_p for each row; also returns the difference
local function distance(self, a, b)
   local diff = (a - b):add(self.eps)
   return diff:norm(self.p, 2), diff
end

-- the gradient of d with respect to a: sign(u) * |u|^(p-1) / d^(p-1), with u = a - b + eps
local function distanceGrad(self, d, diff)
   local p = self.p
   local grad = torch.abs(diff):pow(p - 1):cmul(torch.sign(diff))
   local scale = torch.pow(d, p - 1):clamp(1e-30, math.huge)
   return grad:cdiv(scale:expandAs(grad))
end

local function batch(input)
   assert(torch.type(input) == 'table' and #input == 3, 'input must be a table {anchor, positive, negative}')
   local a, pos, neg = input[1], input[2], input[3]
   if a:dim() == 1 then
      a, pos, neg = a:view(1, -1), pos:view(1, -1), neg:view(1, -1)
   end
   assert(a:dim() == 2, 'anchor, positive and negative must be 1D or 2D')
   return a, pos, neg
end

function TripletMarginCriterion:updateOutput(input)
   local a, pos, neg = batch(input)
   local dPos = distance(self, a, pos)
   local dNeg = distance(self, a, neg)
   if self.swap then
      dNeg = torch.cmin(dNeg, (distance(self, pos, neg)))
   end
   self.output_tensor = (dPos - dNeg):add(self.margin):cmax(0):view(-1)
   if self.reduce == false then
      self.output = self.output_tensor
   else
      self.output = self.output_tensor:sum()
      if self.sizeAverage then
         self.output = self.output / a:size(1)
      end
   end
   return self.output
end

function TripletMarginCriterion:updateGradInput(input, target, gradOutput)
   -- called as backward(input) or as backward(input, nil, gradOutput)
   local a, pos, neg = batch(input)
   local n = a:size(1)
   local dPos, diffPos = distance(self, a, pos)
   local dNeg, diffNeg = distance(self, a, neg)
   local gPos = distanceGrad(self, dPos, diffPos)
   local gNeg = distanceGrad(self, dNeg, diffNeg)

   -- 1 where the swapped distance is the one used
   local useSwap
   local gSwap
   if self.swap then
      local dSwap, diffSwap = distance(self, pos, neg)
      useSwap = dSwap:lt(dNeg):typeAs(a)
      gSwap = distanceGrad(self, dSwap, diffSwap)
      dNeg = torch.cmin(dNeg, dSwap)
   end

   -- the weight of each sample: 0 where the loss is clamped
   local w = (dPos - dNeg):add(self.margin):gt(0):typeAs(a)
   if self.reduce == false then
      if gradOutput then
         w:cmul(gradOutput:viewAs(w))
      end
   else
      local scale = gradOutput and gradOutput[1] or 1
      if self.sizeAverage then
         scale = scale / n
      end
      w:mul(scale)
   end

   local gA = gPos:clone()
   local gP = gPos:clone():mul(-1)
   local gN
   if self.swap then
      local s = useSwap:expandAs(gA)
      local keep = useSwap:clone():mul(-1):add(1):expandAs(gA)
      gA:add(-1, torch.cmul(gNeg, keep))
      gP:add(-1, torch.cmul(gSwap, s))
      gN = torch.cmul(gNeg, keep):add(torch.cmul(gSwap, s))
   else
      gA:add(-1, gNeg)
      gN = gNeg:clone()
   end
   local we = w:expandAs(gA)
   gA:cmul(we); gP:cmul(we); gN:cmul(we)

   self.gradInput = {gA:viewAs(input[1]), gP:viewAs(input[2]), gN:viewAs(input[3])}
   return self.gradInput
end
