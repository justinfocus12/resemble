include("./ModAlg.jl")

Base.@kwdef struct DirectSimulationParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_chunk::Ref{Int64} # 
    Nchunk::Ref{Int64} # we might want to extend the number of whorls / trunk segments 
end
function fullsize(alpm::DirectSimulationParams)
    return alpm.Nchunk[]
end
function slug(alpm::DirectSimulationParams)
    s = @sprintf("DirectSimulation")
    return s
end

struct DirectSimulationScorecard{NFr} <: AbstractScorecard{NFr}
    Rs::Vector{Vector{NFr}} # observables of time ("intensity", e.g., Rain); some kind of "reduction" of the full state vector. Each column is a different observable, and each row is a different timestamp.

    function DirectSimulationScorecard(NFr::Type{<:Real})
        Rs = Vector{Matrix{NFr}}([])
        return new{NFr}(Rs)
    end
end


function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = DirectSimulationScorecard(NFr)
    evolve_algo_state!(ense, scrd, fdic_root, alpm.sime_root, alpm.Nsnap_chunk[], nothing, alpm, phpm)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    parent = Nmemb
    parentEM = ense.memlist[parent]
    sime_init = parentEM.sime_init + parentEM.Nsnap - 1
    fdic = build_fdic_from_parent(parentEM.fdic, alpm.Nsnap_chunk[], Nmemb, alpm, phpm, trajdir)
    evolve_algo_state!(ense, scrd, fdic, sime_init, alpm.Nsnap_chunk[], parent, alpm, phpm)
end

function evolve_algo_state!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, fdic::AbstractMemberFDIC, sime_init::Int64, Nsnap::Int64, parent::Ornt{Int64}, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    Rsnaps = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.Rs, Rsnaps)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=parent)
end

function build_fdic_from_parent(fdic_anc::AbstractMemberFDIC, Nsnap::Int64, Nmemb::Int64, alpm::DirectSimulationParams{NFr}, phpm::TBHParams{NFr}, trajdir::String) where NFr<:Real
    return error("must implement build_fdic_from_parent")
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end
# ----------- Post-analysis methods --------------

function estimate_return_periods(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, block_length::Int64) where NFr<:Real
    Nmemb = enssize(ense)
    Rsnaps = vcat(scrd.Rs[1][1], reduce(vcat, map(Rs->Rs[2:end], scrd.Rs)))
    ssnaps = ense.memlist[1].sime_init .+ (0:length(Rsnaps))

    Nblocks = div(length(Rsnaps), block_length)
    block_maxima = maximum(reshape(Rsnaps[1:(Nblocks*block_length)], (block_length,Nblocks)); dims=1)[1,:]
    levels,probs = empirical_ccdf(block_maxima)
    periods = return_period_from_exceedance_probability.(probs, Ref(block_length))
    return levels,probs,periods
end

function plot_return_curve(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}
        ;
        plotdir::String, 
        dtsnap::Rational{Int64}, 
        block_length::Int64,
    ) where NFr<:Real
    rlevs,probs,rpers = estimate_return_periods(ense, scrd, alpm, block_length)
    thmax = theme_ax()
    fig = Figure(size=(200,200))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel="Return level", xscale=log10)
    scatterlines!(ax, rpers.*dtsnap, rlevs; marker=:circle, markersize=5, color=:black)
    save(joinpath(plotdir,"return_curve.png"), fig)
end



function plot_spaghettus(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}
        ;
        t_init::Rational{Int64},
        dtsnap::Rational{Int64},
        plotdir::String,
        Rlabel::String="𝑅(𝑡)",
        t_fin::Rational{Int64}=nothing,
    ) where NFr<:Real
    # TODO
    thmax = theme_ax()
    Rlims = reduce((EE,VV)->(min(EE[1],minimum(VV)),max(EE[2],maximum(VV))), scrd.Rs; init=(Inf,-Inf))
    Rsnaps = vcat(scrd.Rs[1][1], reduce(vcat, map(Rs->Rs[2:end], scrd.Rs)))
    #tsnaps = vcat(t_init, reduce(vcat, map(memb->snaps_of_member(ense.memlist[memb][2][2:end], 1:Nmemb))))
    tsnaps = t_init .+ dtsnap.*(0:length(Rsnaps)-1)
    if isnothing(t_fin); t_fin = tsnaps[end]; end

    fig = Figure(size=(500,200))
    lout = fig[1,1] = GridLayout()

    ax1 = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡"), ylabel=Rlabel, ylabelrotation=0, xlabelvisible=true, xticklabelsvisible=true, limits=((t_init,t_fin), Rlims))
    lineargs = (; color=:black, linewidth=1, linestyle=:solid)
    lines!(ax1, tsnaps, Rsnaps; lineargs...)

    save(joinpath(plotdir,"spaghettus.png"), fig)
end

