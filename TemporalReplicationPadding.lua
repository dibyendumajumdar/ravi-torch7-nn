local TemporalReplicationPadding, parent =
   torch.class('nn.TemporalReplicationPadding', 'nn.Module')

-- Pads the last dimension of a 2D (planes x width) or 3D (batch x planes x width) input.
-- Note the layout: the padded dimension is the last one, as in the Spatial modules,
-- and not the first one as in nn.TemporalConvolution.
function TemporalReplicationPadding:__init(pad_l, pad_r)
   parent.__init(self)
   self.pad_l = pad_l
   self.pad_r = pad_r or self.pad_l
end

function TemporalReplicationPadding:updateOutput(input)
   if input:dim() == 2 or input:dim() == 3 then
      input.THNN.TemporalReplicationPadding_updateOutput(
         input, self.output, self.pad_l, self.pad_r)
   else
      error('input must be 2 or 3-dimensional')
   end
   return self.output
end

function TemporalReplicationPadding:updateGradInput(input, gradOutput)
   local nd = input:dim()
   if (nd == 2 or nd == 3) and gradOutput:dim() == nd then
      assert(input:size(1) == gradOutput:size(1)
             and (nd == 2 or input:size(2) == gradOutput:size(2))
             and input:size(nd) + self.pad_l + self.pad_r == gradOutput:size(nd),
             'input and gradOutput must be compatible in size')
   else
      error('input and gradOutput must be 2 or 3-dimensional and have equal number of dimensions')
   end
   input.THNN.TemporalReplicationPadding_updateGradInput(
      input, gradOutput, self.gradInput, self.pad_l, self.pad_r)
   return self.gradInput
end

function TemporalReplicationPadding:__tostring__()
   return torch.type(self) .. string.format('(l=%d, r=%d)', self.pad_l, self.pad_r)
end
