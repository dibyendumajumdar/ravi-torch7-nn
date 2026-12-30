local GridSampler, parent = torch.class('nn.GridSampler', 'nn.Module')

--[[
Samples an input at the positions given by a grid, with bilinear (4D input) or
trilinear (5D input) interpolation.

The input of the module is a table {input, grid}:
  input: batch x planes x height x width             grid: batch x oheight x owidth x 2
  input: batch x planes x depth x height x width     grid: batch x odepth x oheight x owidth x 3
The grid holds (x, y) or (x, y, z) positions between -1 and 1; -1 is the left / top / front
edge of the input and 1 the opposite edge.

nn.GridSampler([paddingMode])
  paddingMode: 'zeros' (default): positions outside the input read 0
               'border': positions outside the input read the nearest edge value

gradInput is a table {gradInput, gradGrid}.
--]]

function GridSampler:__init(paddingMode)
   parent.__init(self)
   paddingMode = paddingMode or 'zeros'
   assert(paddingMode == 'zeros' or paddingMode == 'border', "paddingMode must be 'zeros' or 'border'")
   self.paddingMode = paddingMode
   self.gradInput = {torch.Tensor(), torch.Tensor()}
end

local function kernel(input)
   if input:dim() == 4 then
      return 'SpatialGridSamplerBilinear'
   elseif input:dim() == 5 then
      return 'VolumetricGridSamplerBilinear'
   end
   error('GridSampler: the input must be 4D or 5D')
end

function GridSampler:updateOutput(input)
   local data, grid = input[1], input[2]
   data.THNN[kernel(data) .. '_updateOutput'](
      data,
      grid,
      self.output,
      self.paddingMode == 'border' and 1 or 0
   )
   return self.output
end

function GridSampler:updateGradInput(input, gradOutput)
   local data, grid = input[1], input[2]
   data.THNN[kernel(data) .. '_updateGradInput'](
      data,
      self.gradInput[1],
      grid,
      self.gradInput[2],
      gradOutput,
      self.paddingMode == 'border' and 1 or 0
   )
   return self.gradInput
end

function GridSampler:clearState()
   self.gradInput[1]:set()
   self.gradInput[2]:set()
   self.output:set()
   return self
end

function GridSampler:__tostring__()
   return torch.type(self) .. string.format("('%s')", self.paddingMode)
end
