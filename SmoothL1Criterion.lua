local SmoothL1Criterion, parent = torch.class('nn.SmoothL1Criterion', 'nn.Criterion')

function SmoothL1Criterion:__init(sizeAverage)
   parent.__init(self)
   if sizeAverage ~= nil then
     self.sizeAverage = sizeAverage
   else
     self.sizeAverage = true
   end
end

function SmoothL1Criterion:updateOutput(input, target)
   self.output_tensor = self.output_tensor or input.new(1)
   input.THNN.SmoothL1Criterion_updateOutput(
      input,
      target,
      self.output_tensor,
      self.sizeAverage,
      self.reduce ~= false
   )
   self.output = self:lossOutput(self.output_tensor)
   return self.output
end

function SmoothL1Criterion:updateGradInput(input, target, gradOutput)
   input.THNN.SmoothL1Criterion_updateGradInput(
      input,
      target,
      self:lossGradOutput(gradOutput),
      self.gradInput,
      self.sizeAverage,
      self.reduce ~= false
   )
   return self.gradInput
end
