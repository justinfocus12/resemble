include("./ModAlg.jl")
import Enzyme as Enz

Base.@kwdef struct MiniBranchParams{NFr<:Real} <: AbstractAlgoParams
    pert_scale::NFr # perturbations will be in the interval (-pert_scale/2, pert_scale/2), the first one being 0 
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    # TODO extend to an S2S-like dataset 
end
function slug(alpm::MiniBranchParams)
    s = @sprintf("MiniBranch_psc%.0E", alpm.pert_scale)
    return s
end

struct MiniBranchScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{NFr} # scalar perturbations (will also go into forming the FDICs)
    Rs::Vector{Vector{NFr}} # function of time ("intensity", e.g., Rain); some kind of "reduction" of the full state vector 
    Ss::Vector{NFr} # scalar scores that are computable from R(t) alone ("severity", e.g., "storm")
    dSs::Vector{NFr} # predicted derivatives 
    function MiniBranchScorecard(NFr::Type{<:Real})
        perts = Vector{NFr}([])
        Rs = Vector{Vector{NFr}}([])
        Ss = Vector{NFr}([])
        dSs = Vector{NFr}([])
        return new{NFr}(perts, Rs, Ss, dSs)
    end
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::MiniBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = MiniBranchScorecard(NFr)
    u_init = jldopen(fdic_root.init_cond_filepath, "r") do f
        return f["u"]
    end
    # ------------ the main computation happens here ----
    R = integrate_and_observe(phpm, u_init, fdic_root) #
    # ----------------------------------------------
    S = severity_from_intensity(R)
    dS = 0.0 # TODO 
    push!(scrd.perts, fdic_root.pert)
    push!(scrd.Rs, R)
    push!(scrd.Ss, S)
    push!(scrd.dSs, dS)
    add_member!(ense, EnsembleMember(fdic_root, alpm.sime_root, alpm.Nsnap_trunk); parent=nothing)
    return ense, scrd
end



function extend_ensemble!(ense::Ensemble, scrd::MiniBranchScorecard{NFr}, alpm::MiniBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    i_branch = Nmemb
    sime_init = alpm.sime_root + alpm.Nsnap_trunk - 1
    u_init = jldopen(ense.memlist[1].fdic.term_cond_filepath, "r") do f
        return f["u"]
    end
    function Sfunc(qert::NFr)
        fdic = build_fdic_from_ancestor(ense.memlist[1].fdic, Nmemb, qert, alpm, phpm) # more generally, make this a function of scrd, e.g., for adaptive optimization  
        # ---------- the main computation happens here ---------
        dR,R = integrate_and_observe(phpm, u_init, fdic) 
        # ------------------------------------------------------
        S = severity_from_intensity(R)
        push!(scrd.perts, qert)
        push!(scrd.Rs, R)
        add_member!(ense, EnsembleMember(fdic, sime_init, alpm.Nsnap_branch); parent=1)
        return S
    end
    pert = alpm.pert_scale * NFr(van_der_corput(i_branch) - 1//2)
    dS,S = Enz.autodiff(Enz.ForwardWithPrimal, Enz.Const(Sfunc), Enz.Duplicated(pert, NFr(1)))
    push!(scrd.Ss, S)
    push!(scrd.dSs, dS)
end


# ----------- Post-analysis methods --------------
function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end




