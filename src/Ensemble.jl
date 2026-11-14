

abstract type AbstractMemberFDIC end # files, duration, and initial condition
function time_from_sime end

struct EnsembleMember
    # Timing doesn't have to correlate with numerical timestep or physical time units 
    fdic::AbstractMemberFDIC 
    # Although FDIC typically has the timespan as attributes of its own, there are some algorithms that call for stopping the simulation upon crossing some threshold, which means the final time might not be known in advance and so can't go into FDIC. The sime_init and Nsnap fields of EnsembleMember should be created only after the integration is finished. 
    sime_init::Int64 # time is measured in "SI" units: snapshot index 
    Nsnap::Int64 # how many time intervals are in this trajectory segment
end
struct Ensemble
    memblist::Vector{EnsembleMember}
    famtree::Graphs.SimpleDiGraph{Int64} 
end

function Ensemble() 
    memblist = Vector{EnsembleMember}([])
    famtree = Graphs.SimpleDiGraph{Int64}(0)
    return Ensemble(memblist, famtree)
end

function Base.cat(ense1::Ensemble, ense2::Ensemble)
    memblist = vcat(ense1.memblist, ense2.memblist)
    famtree = Graphs.blockdiag(ense1.famtree, ense2.famtree)
    ense = Ensemble(memblist, famtree)
    return ense
end

function get_subensemble(ense::Ensemble, membs::Vector{Int64}) 
    famtree,vmap = Graphs.induced_subgraph(ense.famtree, membs)
    return Ensemble(ense.memblist[membs],famtree),vmap

    #famtree = Graphs.SimpleDiGraph{Int64}(0)
    #for v in Graphs.edges(ense.famtree)
    #    s,d = Graphs.src(v),Graphs.dst(v)
    #    ssub = findfirst(==(s),membs)
    #    dsub = findfirst(==(d),membs)
    #    if (!isnothing(ssub)) && (!isnothing(dsub))
    #        Graphs.add_edge!(famtree, ssub, dsub)
    #    end
    #end
    #return Ensemble(ense.memblist[membs],famtree)
end

function get_fdic(memb::Int64, ense::Ensemble) end
function Base.size(ense::Ensemble); return length(ense.memblist); end # overloads the size method

function add_member!(ense::Ensemble, memb::EnsembleMember; parentmemb::Ornt{Int64}=nothing)
    Nmemb = size(ense)
    push!(ense.memblist, memb)
    if isa(ense.famtree, Graphs.SimpleDiGraph)
        Graphs.add_vertex!(ense.famtree)
        if !isnothing(parentmemb)
            Graphs.add_edge!(ense.famtree, parentmemb, Nmemb+1)
        end
    end
end

function write_ensemble(ense::Ensemble, simdir::String)
    jldopen(joinpath(simdir, "ensemble.jld2"), "w") do f
        f["ense"] = ense # TODO maybe serialize 
    end
end

# -------- Graphs utilities ----------------


function num_whorls(gg::Graphs.DiGraph; born_rule=first)
    (Graphs.nv(gg) == 0) && error("Ill-defined depth for empty graph")
    ancestor = born_rule(Graphs.vertices(gg))
    nw = 0 # if only a single lone ancestor, will return 0
    descendants = Graphs.outneighbors(gg, ancestor)
    while !isempty(descendants)
        nw += 1
        next_parent = born_rule(descendants)
        descendants = Graphs.outneighbors(gg, next_parent)
    end
    return nw
end

function whorl_widths(gg::Graphs.DiGraph; born_rule=first)
    (Graphs.nv(gg) == 0) && error("Ill-defined depth for empty graph")
    ancestor = born_rule(Graphs.vertices(gg))
    widths = Vector{Int64}([])
    descendants = Graphs.outneighbors(gg, ancestor)
    while !isempty(descendants)
        push!(widths, length(descendants))
        next_parent = born_rule(descendants)
        descendants = Graphs.outneighbors(gg, next_parent)
    end
    return widths
end

function whorl_members(gg::Graphs.DiGraph, whorl::Int64; born_rule=first)
    members = [1] 
    ancestor = born_rule(members)
    for wh = 1:whorl
        members = Graphs.outneighbors(gg, ancestor)
        ancestor = born_rule(members)
    end
    return members
end

function siblings_of(gg::Graphs.DiGraph, v::Int64)
    siblings = Graphs.outneighbors(gg, Graphs.inneighbors(gg,v)[1])
    return siblings
end


function branch_sibrank(gg::Graphs.DiGraph, v::Int64)
    siblings = siblings_of(gg, v)
    c = sum(<=(v), siblings)
    return c,length(siblings)
end

# ----------- Post-analysis convenience functions -------

function membsimes(memb::EnsembleMember)
    ssnaps = memb.sime_init .+ collect(0:memb.Nsnap)
    return ssnaps
end 
function membsimes(memb::Int64, ense::Ensemble)
    return membsimes(ense.memblist[memb])
end 
