local AbsCriterion, parent = torch.class('nn.AbsCriterion', 'nn.Criterion')

function AbsCriterion:__init(sizeAverage)
   parent.__init(self)
   if sizeAverage ~= nil then
      self.sizeAverage = sizeAverage
   else
      self.sizeAverage = true
   end
end

function AbsCriterion:updateOutput(input, target)
   self.output_tensor = self.output_tensor or input.new(1)
   input.THNN.AbsCriterion_updateOutput(
      input,
      target,
      self.output_tensor,
      self.sizeAverage,
      self.reduce ~= false
   )
   self.output = self:lossOutput(self.output_tensor)
   return self.output
end

function AbsCriterion:updateGradInput(input, target, gradOutput)
   input.THNN.AbsCriterion_updateGradInput(
      input,
      target,
      self:lossGradOutput(gradOutput),
      self.gradInput,
      self.sizeAverage,
      self.reduce ~= false
   )
   return self.gradInput
end
