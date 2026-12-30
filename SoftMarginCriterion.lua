local SoftMarginCriterion, parent = torch.class('nn.SoftMarginCriterion', 'nn.Criterion')

function SoftMarginCriterion:__init()
   parent.__init(self)
   self.sizeAverage = true
end

function SoftMarginCriterion:updateOutput(input, target)
   self.output_tensor = self.output_tensor or input.new(1)
   input.THNN.SoftMarginCriterion_updateOutput(
      input, target,
      self.output_tensor,
      self.sizeAverage,
      self.reduce ~= false)
   self.output = self:lossOutput(self.output_tensor)
   return self.output
end

function SoftMarginCriterion:updateGradInput(input, target, gradOutput)
   input.THNN.SoftMarginCriterion_updateGradInput(
      input, target,
      self:lossGradOutput(gradOutput),
      self.gradInput,
      self.sizeAverage,
      self.reduce ~= false)
   return self.gradInput
end
