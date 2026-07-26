include("./ModAlgEns.jl")

Base.@kwdef struct MiniBranchParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    # TODO extend to an S2S-like dataset 
end
function slug(par::MiniBranchParams)
    s = @sprintf("MiniBranch_sinit%d_Nstr%d_Nsbr%d_Nbr%d", getfield.(par, (:sime_root, :Nsnap_trunk, :Nsnap_branch, :Nbranch))...)
    return s
end

struct MiniBranchScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{NFr} # scalar perturbations (will also go into forming the FDICs)
    Rs::Vector{Vector{NFr}} # function of time ("intensity", e.g., Rain); some kind of "reduction" of the full state vector 
    Ss::Vector{NFr} # scalar scores that are computable from R(t) alone ("severity", e.g., "storm")
    function MiniBranchScorecard(NFr::Type{<:Real})
        perts = Vector{NFr}(0)
        Rs = Vector{Vector{NFr}}([])
        Ss = Vector{NFr}([])
        return new{NFr}(perts, Rs, Ss)
    end
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::MiniBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = MiniBranchScorecard{NFr}(NFr)
    # ------------ the main computation happens here ----
    R = integrate_and_observe(phpm, fdic_root) #
    # ----------------------------------------------
    S = severity_from_intensity(R)
    push!(scrd.Rs, R)
    push!(scrd.Ss, S)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=nothing)
    return ense, scrd
end



function extend_ensemble!(ense::Ensemble, scrd::MiniBranchScoreCard{NFr}, alpm::MiniBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmem = enssize(ense)
    @assert Nmem>0
    i_branch = Nmem
    sime_init = alpm.sime_root + alpm.Nsnap_trunk
    pert = van_der_corput(NFr, i_branch)
    fdic = build_fdic_from_ancestor(ense.memlist[1].fdic, sime_init, pert, alpm, phpm) # more generally, make this a function of scrd, e.g., for adaptive optimization  
    # ---------- the main computation happens here ---------
    R = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    S = severity_from_intensity(R)
    push!(scrd.Rs, R)
    push!(scrd.Ss, S)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=(Nmem==0 ? nothing : Nmem))
end


# ----------- Post-analysis methods --------------
function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end




