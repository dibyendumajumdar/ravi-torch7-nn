local DistKLDivCriterion, parent = torch.class('nn.DistKLDivCriterion', 'nn.Criterion')

function DistKLDivCriterion:__init()
   parent.__init(self)
   self.sizeAverage = true
end

function DistKLDivCriterion:updateOutput(input, target)
   assert(input:dim() == target:dim() and
      torch.LongTensor(input:size()):eq(torch.LongTensor(target:size())):all(),
      'input and target should have the same size')
   self.output_tensor = self.output_tensor or input.new(1)
   input.THNN.DistKLDivCriterion_updateOutput(
      input,
      target,
      self.output_tensor,
      self.sizeAverage,
      self.reduce ~= false
   )
   self.output = self:lossOutput(self.output_tensor)
   return self.output
end

function DistKLDivCriterion:updateGradInput(input, target, gradOutput)
   assert(input:dim() == target:dim() and
      torch.LongTensor(input:size()):eq(torch.LongTensor(target:size())):all(),
      'input and target should have the same size')
   input.THNN.DistKLDivCriterion_updateGradInput(
      input,
      target,
      self:lossGradOutput(gradOutput),
      self.gradInput,
      self.sizeAverage,
      self.reduce ~= false
   )
   return self.gradInput
end
