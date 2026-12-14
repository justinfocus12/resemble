module Resemble

using Printf: @sprintf,@printf
using Infiltrator: @infiltrate
using UnPack: @unpack
using Statistics: quantile, median, mean
using LogExpFunctions: softmax 
using JLD2: jldopen
import DataStructures as DaSt
import Graphs
import Random
import QuasiMonteCarlo
using CairoMakie

# generally useful stuff
include("utils.jl")

# Type definitions / interfaces
include("Ensemble.jl")
include("AlgorithmInterface.jl")
include("StatisticalEstimation.jl")

#Algorithm implementations 
include("DirectSimulation.jl")
include("Branching.jl")
include("MultilevelSplitting.jl")
include("DiffusionMonteCarlo.jl")

export 
    # types
    Ornt,
    mapnt,
    EnsembleMember,
    Ensemble,
    AbstractMemberFDIC,
    AbstractPhysicsParams,
    AbstractAlgoParams,
    AbstractScorecard,

    # ensemble management
    size,
    add_member!,
    write_ensemble,
    siblings_of,
    ssnaps_of_member,
    whorl_members,

    # algorithm-running and diagnosis
    load_intensities,
    load_observable_scalar,
    # algorithm-agnostic 
    save_algo_state,
    load_algo_state,
    write_scorecard,

    # multiply dispatched
    fullsize,
    slug,
    integrate_and_observe,
    initialize_ensemble!,
    extend_ensemble!,
    evolve_algo_state!,
    build_fdic_from_parent,
    intensity_fun,
    severity_from_intensity,

    # algorithm-specific
    DirectSimulationParams,
    DirectSimulationScorecard

end
