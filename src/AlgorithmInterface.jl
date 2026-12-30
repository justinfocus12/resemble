
# ------ Type definitions -------
"""Physical and numerical parameters for integrating a dynamical system"""
abstract type AbstractPhysicsParams{NFr<:Real} end
"""Parameters for a rare event algorithm, nothing to do with physical parameters"""
abstract type AbstractAlgoParams end # things essential to the algorithm that don't depend on the physics 
"""Sufficient statistics from an ensemble to determine how to extend it according to a certain algorithm"""
abstract type AbstractScorecard{NFr<:Real} end  # progress of ensemble members etc 


# ------- Functions that must be implemented -----
function initialize_ensemble end
function extend_ensemble! end
function integrate_and_observe end
function get_sime_init(::AbstractMemberFDIC) end
function get_duration(::AbstractMemberFDIC) end

get_sime_term(fdic::AbstractMemberFDIC) = get_sime_init(fdic) + get_duration(fdic)

get_sime_init(memb::Int64, ense::Ensemble) = get_sime_init(ense.memblist[memb].fdic)
get_duration(memb::Int64, ense::Ensemble) = get_duration(ense.memblist[memb].fdic)
get_sime_term(memb::Int64, ense::Ensemble) = get_sime_init(memb,ense) + get_duration(memb, ense)

function save_algo_state(ense::Ensemble, scrd::AbstractScorecard, simdir::String)
    write_ensemble(ense, simdir)
    write_scorecard(scrd, simdir)
end

function load_algo_state(simdir::String)
    ense = jldopen(joinpath(simdir, "ensemble.jld2"), "r") do f
        return f["ense"] # TODO maybe serialize 
    end
    scrd = jldopen(joinpath(simdir, "scorecard.jld2"), "r") do f
        return f["scrd"] # TODO maybe serialize 
    end
    return ense, scrd
end

function write_algopar(alpm::AbstractAlgoParams, simdir::String)
    jldopen(joinpath(simdir, "algopar.jld2"), "w") do f
        f["alpm"] = alpm # TODO maybe serialize 
    end
end

function write_scorecard(scrd::AbstractScorecard, simdir::String)
    jldopen(joinpath(simdir, "scorecard.jld2"), "w") do f
        f["scrd"] = scrd # TODO maybe serialize 
    end
end

function load_sime(memb::Int64, ense::Ensemble)
    return collect(range(
                         get_sime_init(ense.memblist[memb].fdic), 
                         get_sime_init(ense.memblist[memb].fdic)+get_duration(ense.memblist[memb].fdic); 
                         step=1)
                  )
end





#end # module ModAlgEns
