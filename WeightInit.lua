--[[
   Weight initialisation functions (torch.nn.init of PyTorch).

   Each function fills the given tensor in place and returns it, for example:

      local conv = nn.SpatialConvolution(3, 16, 5, 5)
      nn.init.kaimingNormal(conv.weight, 0, 'fan_in', 'relu')
      nn.init.constant(conv.bias, 0)

   The file is not called init.lua because that is the nn package itself.
--]]

nn.init = {}
local init = nn.init

-- The recommended gain for a non-linearity: 'linear', 'conv1d', 'conv2d', 'conv3d',
-- 'conv_transpose1d', 'conv_transpose2d', 'conv_transpose3d', 'sigmoid', 'tanh', 'relu',
-- or 'leaky_relu' (param is the negative slope, 0.01 by default).
function init.calculateGain(nonlinearity, param)
   local linear = {linear = true, conv1d = true, conv2d = true, conv3d = true,
      conv_transpose1d = true, conv_transpose2d = true, conv_transpose3d = true, sigmoid = true}
   if linear[nonlinearity] then
      return 1
   elseif nonlinearity == 'tanh' then
      return 5 / 3
   elseif nonlinearity == 'relu' then
      return math.sqrt(2)
   elseif nonlinearity == 'leaky_relu' then
      local slope = param
      if slope == nil then
         slope = 0.01
      end
      assert(type(slope) == 'number', 'the negative slope must be a number')
      return math.sqrt(2 / (1 + slope * slope))
   end
   error('unsupported nonlinearity ' .. tostring(nonlinearity))
end

-- Values from the uniform distribution between a and b (default 0 and 1).
function init.uniform(tensor, a, b)
   return tensor:uniform(a or 0, b or 1)
end

-- Values from the normal distribution (default mean 0 and standard deviation 1).
function init.normal(tensor, mean, std)
   return tensor:normal(mean or 0, std or 1)
end

function init.constant(tensor, value)
   return tensor:fill(value)
end

-- The identity matrix, for a 2D tensor.
function init.eye(tensor)
   assert(tensor:dim() == 2, 'only tensors with 2 dimensions are supported')
   tensor:zero()
   for i = 1, math.min(tensor:size(1), tensor:size(2)) do
      tensor[i][i] = 1
   end
   return tensor
end

-- The Dirac delta function, for the 3D, 4D or 5D weight of a convolution
-- (output planes x input planes x kernel): the convolution then copies as many input
-- planes as it can to the output.
function init.dirac(tensor)
   local nd = tensor:dim()
   assert(nd >= 3 and nd <= 5, 'only tensors with 3, 4 or 5 dimensions are supported')
   tensor:zero()
   for d = 1, math.min(tensor:size(1), tensor:size(2)) do
      -- the middle of each kernel dimension (rounded down, counting from 0, as in PyTorch)
      local index = {d, d}
      for k = 3, nd do
         index[k] = math.floor(tensor:size(k) / 2) + 1
      end
      tensor[index] = 1
   end
   return tensor
end

-- The number of inputs and outputs of a unit, from the size of a weight tensor:
-- outputs x inputs for nn.Linear, outputs x inputs x kernel for a convolution.
function init.calculateFanInAndFanOut(tensor)
   local nd = tensor:dim()
   assert(nd >= 2, 'fan in and fan out can not be computed for a tensor with less than 2 dimensions')
   local field = 1
   for k = 3, nd do
      field = field * tensor:size(k)
   end
   return tensor:size(2) * field, tensor:size(1) * field
end

local function fan(tensor, mode)
   mode = mode or 'fan_in'
   assert(mode == 'fan_in' or mode == 'fan_out', "mode must be 'fan_in' or 'fan_out'")
   local fanIn, fanOut = init.calculateFanInAndFanOut(tensor)
   return mode == 'fan_in' and fanIn or fanOut
end

-- Glorot and Bengio (2010): uniform between -a and a,
-- a = gain * sqrt(6 / (fan_in + fan_out)).
function init.xavierUniform(tensor, gain)
   local fanIn, fanOut = init.calculateFanInAndFanOut(tensor)
   local std = (gain or 1) * math.sqrt(2 / (fanIn + fanOut))
   local a = math.sqrt(3) * std
   return tensor:uniform(-a, a)
end

-- Glorot and Bengio (2010): normal with standard deviation gain * sqrt(2 / (fan_in + fan_out)).
function init.xavierNormal(tensor, gain)
   local fanIn, fanOut = init.calculateFanInAndFanOut(tensor)
   return tensor:normal(0, (gain or 1) * math.sqrt(2 / (fanIn + fanOut)))
end

-- He et al. (2015): uniform between -bound and bound, bound = gain * sqrt(3 / fan).
-- a is the negative slope of the rectifier after the layer (default 0), mode is 'fan_in'
-- (default) or 'fan_out', nonlinearity is 'leaky_relu' (default) or 'relu'.
function init.kaimingUniform(tensor, a, mode, nonlinearity)
   local gain = init.calculateGain(nonlinearity or 'leaky_relu', a or 0)
   local bound = math.sqrt(3) * gain / math.sqrt(fan(tensor, mode))
   return tensor:uniform(-bound, bound)
end

-- He et al. (2015): normal with standard deviation gain / sqrt(fan).
function init.kaimingNormal(tensor, a, mode, nonlinearity)
   local gain = init.calculateGain(nonlinearity or 'leaky_relu', a or 0)
   return tensor:normal(0, gain / math.sqrt(fan(tensor, mode)))
end

-- Saxe et al. (2013): a (semi) orthogonal matrix, times gain. The tensor is taken as
-- size(1) rows by the product of the other sizes.
function init.orthogonal(tensor, gain)
   assert(tensor:dim() >= 2, 'only tensors with 2 or more dimensions are supported')
   local rows = tensor:size(1)
   local cols = tensor:nElement() / rows
   local flat = tensor.new(rows, cols):normal(0, 1)
   if rows < cols then
      flat = flat:t():clone()
   end
   local q, r = torch.qr(flat)
   -- make the decomposition unique: the diagonal of r positive
   local sign = torch.sign(torch.diag(r))
   q:cmul(sign:view(1, -1):expandAs(q))
   if rows < cols then
      q = q:t()
   end
   tensor:copy(q:contiguous():viewAs(tensor))
   tensor:mul(gain or 1)
   return tensor
end

-- Martens (2010): a 2D tensor where a fraction `sparsity` of each column is 0 and the other
-- elements are from the normal distribution with standard deviation std (default 0.01).
function init.sparse(tensor, sparsity, std)
   assert(tensor:dim() == 2, 'only tensors with 2 dimensions are supported')
   local rows, cols = tensor:size(1), tensor:size(2)
   local zeros = math.ceil(rows * sparsity)
   tensor:normal(0, std or 0.01)
   for col = 1, cols do
      local order = torch.randperm(rows)
      for k = 1, zeros do
         tensor[order[k]][col] = 0
      end
   end
   return tensor
end
