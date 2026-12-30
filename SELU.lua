local SELU, parent = torch.class('nn.SELU', 'nn.ELU')

--[[
   Günter Klambauer, Thomas Unterthiner, Andreas Mayr, Sepp Hochreiter
   Self-Normalizing Neural Networks
   https://arxiv.org/abs/1706.02515

   f(x) = scale * (max(0, x) + min(0, alpha * (exp(x) - 1)))
   with fixed alpha and scale (torch.nn.SELU of PyTorch).
--]]

function SELU:__init(inplace)
   parent.__init(self, 1.6732632423543772848170429916717, inplace)
   self.scale = 1.0507009873554804934193349852946
end

function SELU:__tostring__()
   return torch.type(self)
end
