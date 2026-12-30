local Fold, parent = torch.class('nn.Fold', 'nn.Module')

--[[
The reverse of nn.Unfold: puts sliding blocks back into a
[batch x] planes x oH x oW output. Where blocks overlap their values are added.

nn.Fold(oW, oH, kW, kH [, dW, dH, padW, padH, dilationW, dilationH])

The input is [batch x] (planes * kH * kW) x L, with L the number of blocks that
an input of oH x oW gives with these parameters.
--]]

-- The C code resizes an input without a batch dimension in place and does not put it
-- back, so such an input is given a batch dimension of 1 here.
local function addBatch(t)
   return t:view(1, table.unpack(t:size():totable()))
end

function Fold:__init(oW, oH, kW, kH, dW, dH, padW, padH, dilationW, dilationH)
   parent.__init(self)
   self.oW = oW
   self.oH = oH
   self.kW = kW
   self.kH = kH
   self.dW = dW or 1
   self.dH = dH or 1
   self.padW = padW or 0
   self.padH = padH or self.padW
   self.dilationW = dilationW or 1
   self.dilationH = dilationH or 1
end

function Fold:updateOutput(input)
   local batched = input:dim() == 3
   if not batched then
      input = addBatch(input)
   end
   input.THNN.Col2Im_updateOutput(
      input,
      self.output,
      self.oH, self.oW,
      self.kH, self.kW,
      self.dilationH, self.dilationW,
      self.padH, self.padW,
      self.dH, self.dW
   )
   if not batched then
      self.output = self.output:squeeze(1)
   end
   return self.output
end

function Fold:updateGradInput(input, gradOutput)
   local batched = input:dim() == 3
   if not batched then
      gradOutput = addBatch(gradOutput)
   end
   input.THNN.Col2Im_updateGradInput(
      gradOutput,
      self.gradInput,
      self.kH, self.kW,
      self.dilationH, self.dilationW,
      self.padH, self.padW,
      self.dH, self.dW
   )
   if not batched then
      self.gradInput = self.gradInput:squeeze(1)
   end
   return self.gradInput
end

function Fold:__tostring__()
   return torch.type(self) .. string.format('(%dx%d, %dx%d, %d,%d, %d,%d, %d,%d)', self.oW, self.oH,
      self.kW, self.kH, self.dW, self.dH, self.padW, self.padH, self.dilationW, self.dilationH)
end
