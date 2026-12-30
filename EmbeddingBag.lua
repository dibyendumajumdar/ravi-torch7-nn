local EmbeddingBag, parent = torch.class('nn.EmbeddingBag', 'nn.Module')

--[==[
   Sums or averages the embeddings of bags of indices (torch.nn.EmbeddingBag of PyTorch).

   nn.EmbeddingBag(nIndex, nOutput [, mode])     mode is 'mean' (default) or 'sum'

   The input is either
     * a LongTensor of batch x bagSize: each row is a bag, or
     * a table {indices, offsets} of two 1D LongTensors, for bags of different sizes:
       bag i is made of indices[offsets[i]] up to indices[offsets[i+1] - 1] (the last bag
       goes to the end). offsets[1] is 1.
   The output is nBag x nOutput.
]==]

function EmbeddingBag:__init(nIndex, nOutput, mode)
   parent.__init(self)
   self.mode = mode or 'mean'
   assert(self.mode == 'mean' or self.mode == 'sum', "mode must be 'mean' or 'sum'")
   self.lookup = nn.LookupTable(nIndex, nOutput)
   self.weight = self.lookup.weight
   self.gradWeight = self.lookup.gradWeight
   self.gradInput = torch.Tensor()
end

function EmbeddingBag:reset(stdv)
   self.lookup:reset(stdv)
   return self
end

-- first index and length of every bag
local function bags(indices, offsets)
   assert(indices:dim() == 1 and offsets:dim() == 1, 'indices and offsets must be 1D')
   assert(offsets:nElement() > 0 and offsets[1] == 1, 'first offset must be 1')
   local n, list = indices:nElement(), {}
   for i = 1, offsets:nElement() do
      local first = offsets[i]
      local last = i < offsets:nElement() and offsets[i + 1] - 1 or n
      assert(first >= 1 and last <= n and last >= first - 1, 'offsets must be increasing and inside indices')
      list[i] = {first, last - first + 1}
   end
   return list
end

function EmbeddingBag:updateOutput(input)
   local nOutput = self.weight:size(2)
   if torch.type(input) == 'table' then
      local indices, offsets = input[1], input[2]
      local list = bags(indices, offsets)
      local embedded = self.lookup:updateOutput(indices)
      self.output:resize(offsets:nElement(), nOutput):zero()
      for i, bag in ipairs(list) do
         if bag[2] > 0 then
            local sum = embedded:narrow(1, bag[1], bag[2]):sum(1)
            if self.mode == 'mean' then
               sum:div(bag[2])
            end
            self.output[i]:copy(sum)
         end
      end
   else
      assert(input:dim() == 2, 'input must be batch x bagSize, or a table {indices, offsets}')
      local embedded = self.lookup:updateOutput(input)
      local sum = self.mode == 'mean' and embedded:mean(2) or embedded:sum(2)
      self.output:resize(input:size(1), nOutput):copy(sum)
   end
   return self.output
end

-- the indices have no gradient
function EmbeddingBag:updateGradInput(input, gradOutput)
   return self.gradInput
end

function EmbeddingBag:accGradParameters(input, gradOutput, scale)
   local nOutput = self.weight:size(2)
   self._grad = self._grad or gradOutput.new()
   if torch.type(input) == 'table' then
      local indices, offsets = input[1], input[2]
      local list = bags(indices, offsets)
      self._grad:resize(indices:nElement(), nOutput)
      for i, bag in ipairs(list) do
         if bag[2] > 0 then
            local rows = self._grad:narrow(1, bag[1], bag[2])
            rows:copy(gradOutput:narrow(1, i, 1):expand(bag[2], nOutput))
            if self.mode == 'mean' then
               rows:div(bag[2])
            end
         end
      end
      self.lookup:accGradParameters(indices, self._grad, scale)
   else
      local n, size = input:size(1), input:size(2)
      self._grad:resize(n, size, nOutput):copy(gradOutput:contiguous():view(n, 1, nOutput):expand(n, size, nOutput))
      if self.mode == 'mean' then
         self._grad:div(size)
      end
      self.lookup:accGradParameters(input, self._grad, scale)
   end
end

function EmbeddingBag:clearState()
   nn.utils.clear(self, '_grad')
   self.lookup:clearState()
   return parent.clearState(self)
end

function EmbeddingBag:__tostring__()
   return string.format('%s(%d, %d, %s)', torch.type(self), self.weight:size(1), self.weight:size(2), self.mode)
end
