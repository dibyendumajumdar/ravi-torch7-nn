local PoissonNLLCriterion, parent = torch.class('nn.PoissonNLLCriterion', 'nn.Criterion')

--[[
   Negative log likelihood of targets with a Poisson distribution
   (torch.nn.PoissonNLLLoss of PyTorch).

   nn.PoissonNLLCriterion([logInput] [, full] [, sizeAverage] [, eps])

   logInput true (default):  loss = exp(input) - target * input
   logInput false:           loss = input - target * log(input + eps)
   full (default false) adds the Stirling approximation of log(target!) for targets above 1:
      target * log(target) - target + 0.5 * log(2 * pi * target)
   It does not depend on the input and so does not change the gradient.
   sizeAverage (default true) averages over the elements; eps is 1e-8 by default.
   With the field reduce set to false the output is the tensor of the losses.
--]]

function PoissonNLLCriterion:__init(logInput, full, sizeAverage, eps)
   parent.__init(self)
   if logInput == nil then logInput = true end
   if sizeAverage == nil then sizeAverage = true end
   self.logInput = logInput
   self.full = full or false
   self.sizeAverage = sizeAverage
   self.eps = eps or 1e-8
end

function PoissonNLLCriterion:updateOutput(input, target)
   assert(input:nElement() == target:nElement(), 'input and target size mismatch')
   target = target:viewAs(input)
   self.output_tensor = self.output_tensor or input.new()
   local loss = self.output_tensor
   if self.logInput then
      loss:resizeAs(input):copy(input):exp():addcmul(-1, target, input)
   else
      loss:resizeAs(input):copy(input):add(self.eps):log():cmul(target):mul(-1):add(input)
   end
   if self.full then
      -- targets of 1 or less are replaced by 1, whose term is then removed by the mask
      local t = torch.cmax(target, 1)
      local stirling = torch.log(t):cmul(t):add(-1, t):add(0.5, torch.log(t * (2 * math.pi)))
      stirling:cmul(target:gt(1):typeAs(input))
      loss:add(stirling)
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

function PoissonNLLCriterion:updateGradInput(input, target, gradOutput)
   assert(input:nElement() == target:nElement(), 'input and target size mismatch')
   target = target:viewAs(input)
   if self.logInput then
      -- exp(x) - t
      self.gradInput:resizeAs(input):copy(input):exp():add(-1, target)
   else
      -- 1 - t / (x + eps)
      self.gradInput:resizeAs(input):copy(input):add(self.eps):cinv():cmul(target):mul(-1):add(1)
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
