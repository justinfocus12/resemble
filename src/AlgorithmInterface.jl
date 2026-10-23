
# ------ Type definitions -------
abstract type AbstractPhysicsParams{NFr<:Real} end
abstract type AbstractAlgoParams end # things essential to the algorithm that don't depend on the physics 
abstract type AbstractScorecard{NFr<:Real} end  # progress of ensemble members etc 


# ------- Functions that must be implemented -----
function initialize_ensemble end
function extend_ensemble! end
function integrate_and_observe end
function get_sime_init(::AbstractMemberFDIC) end
function get_duration(::AbstractMemberFDIC) end

get_sime_init(memb::Int64, ense::Ensemble) = get_sime_init(ense.memblist[memb].fdic)

function save_algo_state(ense::Ensemble, scrd::AbstractScorecard, rootdir::String)
    write_ensemble(ense, rootdir)
    write_scorecard(scrd, rootdir)
end

function load_algo_state(rootdir::String)
    ense = jldopen(joinpath(rootdir, "ensemble.jld2"), "r") do f
        return f["ense"] # TODO maybe serialize 
    end
    scrd = jldopen(joinpath(rootdir, "scorecard.jld2"), "r") do f
        return f["scrd"] # TODO maybe serialize 
    end
    return ense, scrd
end

function write_scorecard(scrd::AbstractScorecard, rootdir::String)
    jldopen(joinpath(rootdir, "scorecard.jld2"), "w") do f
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
