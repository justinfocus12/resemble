using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
import Graphs
using Printf: @sprintf
using Statistics: mean, quantile
import Random
using Infiltrator: @infiltrate
using CairoMakie
import Dates

include("../../src/ModAlgEns.jl")

