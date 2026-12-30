local Unfold, parent = torch.class('nn.Unfold', 'nn.Module')

--[[
Extracts the sliding blocks of a 3D (planes x height x width) or 4D (with batch) input,
the blocks a convolution with the same parameters would see.

nn.Unfold(kW, kH [, dW, dH, padW, padH, dilationW, dilationH])

The output is [batch x] (planes * kH * kW) x L, where L is the number of blocks:
column l holds block l, plane after plane, each plane row after row.
nn.Fold does the reverse.
--]]

-- The C code resizes an input without a batch dimension in place and does not put it
-- back, so such an input is given a batch dimension of 1 here.
local function addBatch(t)
   return t:view(1, table.unpack(t:size():totable()))
end

function Unfold:__init(kW, kH, dW, dH, padW, padH, dilationW, dilationH)
   parent.__init(self)
   self.kW = kW
   self.kH = kH
   self.dW = dW or 1
   self.dH = dH or 1
   self.padW = padW or 0
   self.padH = padH or self.padW
   self.dilationW = dilationW or 1
   self.dilationH = dilationH or 1
end

function Unfold:updateOutput(input)
   local batched = input:dim() == 4
   if not batched then
      input = addBatch(input)
   end
   input.THNN.Im2Col_updateOutput(
      input,
      self.output,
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

function Unfold:updateGradInput(input, gradOutput)
   local nd = input:dim()
   local batched = nd == 4
   if not batched then
      gradOutput = addBatch(gradOutput)
   end
   input.THNN.Im2Col_updateGradInput(
      gradOutput,
      self.gradInput,
      input:size(nd - 1), input:size(nd),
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

function Unfold:__tostring__()
   return torch.type(self) .. string.format('(%dx%d, %d,%d, %d,%d, %d,%d)', self.kW, self.kH,
      self.dW, self.dH, self.padW, self.padH, self.dilationW, self.dilationH)
end
