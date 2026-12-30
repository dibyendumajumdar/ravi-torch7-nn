local Power, parent = torch.class('nn.Power','nn.Module')

function Power:__init(p)
   parent.__init(self)
   self.pow = p
   if not p then
      error('nn.Power(power)')
   end
end

function Power:updateOutput(input)
   self.output:resizeAs(input):copy(input)
   self.output:pow(self.pow)
   return self.output
end

function Power:updateGradInput(input, gradOutput)
   self.gradInput:resizeAs(input):copy(input)
   self.gradInput:pow(self.pow - 1)
   self.gradInput:cmul(gradOutput):mul(self.pow)
   if self.zeroGradAtZero then
      -- for a power below 1 the derivative at 0 is infinite; a module that sets this
      -- field (nn.SpatialLPPooling) wants a gradient of 0 there
      self.gradInput:maskedFill(input:eq(0), 0)
   end
   return self.gradInput
end
