local WeightedMSECriterion, parent = torch.class('nn.WeightedMSECriterion','nn.MSECriterion')

function WeightedMSECriterion:__init(w)
   parent.__init(self)
   self.weight = w:clone()
end

function WeightedMSECriterion:updateOutput(input,target)
   self.buffer = self.buffer or input.new()
   self.buffer:resizeAs(input):copy(target)
   if input:dim() - 1 == self.weight:dim() then
      for i=1,input:size(1) do
         self.buffer[i]:cmul(self.weight)
      end
   else
      self.buffer:cmul(self.weight)
   end
   self.output_tensor = self.output_tensor or input.new(1)
   input.THNN.MSECriterion_updateOutput(
      input,
      self.buffer,
      self.output_tensor,
      self.sizeAverage,
      self.reduce ~= false
   )
   self.output = self:lossOutput(self.output_tensor)
   return self.output
end

function WeightedMSECriterion:updateGradInput(input, target, gradOutput)
   self.buffer:resizeAs(input):copy(target)
   if input:dim() - 1 == self.weight:dim() then
      for i=1,input:size(1) do
         self.buffer[i]:cmul(self.weight)
      end
   else
      self.buffer:cmul(self.weight)
   end
   input.THNN.MSECriterion_updateGradInput(
      input,
      self.buffer,
      self:lossGradOutput(gradOutput),
      self.gradInput,
      self.sizeAverage,
      self.reduce ~= false
   )
   return self.gradInput
end
