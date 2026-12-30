local InstanceNormalization, parent = torch.class('nn.InstanceNormalization', 'nn.GroupNormalization')

--[[
   Instance Normalization (torch.nn.InstanceNorm1d/2d/3d of PyTorch with their default
   track_running_stats=False), https://arxiv.org/abs/1607.08022

   nn.InstanceNormalization(nChannels [, eps] [, affine])

   The input is batch x nChannels x ... . Each channel of each sample is normalised to
   mean 0 and standard deviation 1 over its positions. As in PyTorch there is no learned
   weight and bias unless affine is true.
--]]

function InstanceNormalization:__init(nChannels, eps, affine)
   parent.__init(self, nChannels, nChannels, eps, affine or false)
end

function InstanceNormalization:__tostring__()
   return string.format('%s(%d channels, eps=%g, affine=%s)', torch.type(self),
      self.nChannels, self.eps, tostring(self.affine))
end
