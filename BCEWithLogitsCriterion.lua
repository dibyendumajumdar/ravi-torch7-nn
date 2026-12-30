local BCEWithLogitsCriterion, parent = torch.class('nn.BCEWithLogitsCriterion', 'nn.Criterion')

--[[
   Binary cross entropy on values before the sigmoid (torch.nn.BCEWithLogitsLoss of PyTorch).

   nn.BCEWithLogitsCriterion([weights] [, sizeAverage])

   The same loss as nn.Sigmoid followed by nn.BCECriterion, computed in one step so that
   large positive or negative inputs do not lose precision:

      loss(x, t) = max(x, 0) - x * t + log(1 + exp(-|x|))

   weights is a 1D tensor with a weight for each element of a sample, or a tensor of the
   size of the input. With the field reduce set to false the output is the tensor of the
   losses of the elements.
--]]

function BCEWithLogitsCriterion:__init(weights, sizeAverage)
   parent.__init(self)
   if sizeAverage ~= nil then
      self.sizeAverage = sizeAverage
   else
      self.sizeAverage = true
   end
   if weights ~= nil then
      assert(torch.isTensor(weights), 'weights must be a tensor')
      self.weights = weights
   end
end

local function expandedWeights(self, input)
   local weights = self.weights
   if weights == nil then
      return nil
   end
   if weights:nElement() == input:nElement() then
      return weights:viewAs(input)
   end
   assert(input:dim() == 2 and weights:nElement() == input:size(2),
      'weights must have one element for each element of a sample')
   return weights:view(1, -1):expandAs(input)
end

function BCEWithLogitsCriterion:updateOutput(input, target)
   assert(input:nElement() == target:nElement(), 'input and target size mismatch')
   target = target:viewAs(input)
   self.output_tensor = self.output_tensor or input.new()
   local loss = self.output_tensor
   -- Combine the linear terms first so cancellation cannot erase the small log1p term.
   local linear = torch.cmax(input, 0)
   linear:addcmul(-1, input, target)
   loss:resizeAs(input):copy(input):abs():mul(-1):exp():log1p()
   loss:add(linear)
   local weights = expandedWeights(self, input)
   if weights then
      loss:cmul(weights)
   end
   if self.reduce == false then
      self.output = loss
   else
      self.output = loss:sum()
      if self.sizeAverage then
         self.output = self.output / input:nElement()
      end
   end
   return self.output
end

function BCEWithLogitsCriterion:updateGradInput(input, target, gradOutput)
   assert(input:nElement() == target:nElement(), 'input and target size mismatch')
   target = target:viewAs(input)
   -- sigmoid(x) - t
   self.gradInput:resizeAs(input):copy(input):sigmoid():add(-1, target)
   local weights = expandedWeights(self, input)
   if weights then
      self.gradInput:cmul(weights)
   end
   if self.reduce == false then
      if gradOutput then
         self.gradInput:cmul(gradOutput)
      end
   else
      local scale = gradOutput and gradOutput[1] or 1
      if self.sizeAverage then
         scale = scale / input:nElement()
      end
      self.gradInput:mul(scale)
   end
   return self.gradInput
end
