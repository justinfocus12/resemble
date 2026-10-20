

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
    memlist::Vector{EnsembleMember}
    famtree::Graphs.AbstractGraph{Int64} 
end
# Extend Graphs to allow disjoint unions 
struct DisjointUnionDiGraph{Int64} <: Graphs.AbstractGraph{Int64}
    subDiGraphs::Vector{Graphs.DiGraph{Int64}}
    addresses::Vector{Tuple{Int64,Int64}} # says which subgraph the givn vertex falls into
end
function DisjointUnionDiGraph()
    digs = Vector{Graphs.DiGraph{Int64}}([])
    addresses = Vector{Tuple{Int64,Int64}}([])
    g = DisjointUnionDiGraph(digs, addresses)
    return g
end

function Graphs.add_vertex!(g::DisjointUnionDiGraph{Int64}, parentmemb::Ornt{Int64}=nothing)
    if isnothing(parentmemb)
        newdig = Graphs.SimpleDiGraph(1)
        push!(g.subDiGraphs, newdig)
        push!(g.addresses, (length(g.subDiGraphs)+1, 1))
    else
        i_dig,i_parent = g.addresses[parentmemb]
        subdig = g.subDiGraphs[i_dig]
        Graphs.add_vertex!(subdig)
        Graphs.add_edge!(subdig, i_parent, Graphs.nv(subdig))
        push!(g.addresses, (i_dig, Graphs.nv(subdig)))
    end
end

function Graphs.nv(g::DisjointUnionDiGraph{Int64})
    return sum(Graphs.nv.(g.famtree.subDiGraphs))
end

function Graphs.inneighbors(g::DisjointUnionDiGraph{Int64}, v::Int64)
    addr = g.addresses[v]
    return Graphs.inneighbors(g.subDiGraphs[addr[1]], addr[2])
end

#EnsFamTree = Union{Graphs.SimpleDiGraph{Int64}, DisjointUnionDiGraph{Int64}}

function Base.join(gs::Graphs.SimpleDiGraph{Int64}...)
    digs = vcat(gs...)
    addresses = Vector{Tuple{Int64,Int64}}([])
    for (i,g) in enumerate(gs)
        append!(addresses, [(i,j) for j=1:Graphs.nv(g)])
    end
    return DisjointUnionDiGraph(digs,addresses)
end

function nsubens(ense::Ensemble) # counts the number of sub-ensembles in the 
    if isa(ense.famtree, DisjointUnionDiGraph{Int64})
        return length(ense.famtree.subDiGraphs)
    end
    error("nsubens only defined for ensembles whose family tree is a DisjointUnionDiGraph")
end

function subenssizes(ense::Ensemble)
    if isa(ense.famtree, DisjointUnionDiGraph{Int64})
        return map(i->Graphs.nv(ense.famtree.subDiGraphs[i]), 1:nsubens(ense))
    end
    error("nsubenssizes only defined for ensembles whose family tree is a DisjointUnionDiGraph")
end
function Base.append!(g::DisjointUnionDiGraph{Int64}, h::Graphs.SimpleDiGraph{Int64})
    num_digs = length(g.subDiGraphs)
    append!(g.addresses, [(num_digs+1,j) for j=1:Graphs.nv(h)])
    push!(g.subDiGraphs, h)
end

function Ensemble() 
    memlist = Vector{EnsembleMember}([])
    famtree = Graphs.SimpleDiGraph{Int64}(0)
    return Ensemble(memlist, famtree)
end
function Ensemble_DisjointUnion()
    memlist = Vector{EnsembleMember}([])
    famtree = DisjointUnionDiGraph()
    return Ensemble(memlist, famtree)
end

function Base.join(ense1::Ensemble, ense2::Ensemble)
    memlist = vcat(ense1.memlist, ense2.memlist)
    famtree = join(ense1.famtree, ense2.famtree)
    ense = Ensemble(memlist, famtree)
end

function Base.append!(ense1::Ensemble, ense2::Ensemble)
    append!(ense1.memlist, ense2.memlist)
    append!(ense1.famtree, ense2.famtree)
end

function get_fdic(memb::Int64, ense::Ensemble) end


function enssize(ense::Ensemble); return length(ense.memlist); end # overloads the size method

function add_member!(ense::Ensemble, memb::EnsembleMember; parentmemb::Ornt{Int64}=nothing)
    Nmemb = enssize(ense)
    push!(ense.memlist, memb)
    if isa(ense.famtree, Graphs.SimpleDiGraph)
        Graphs.add_vertex!(ense.famtree)
        if !isnothing(parentmemb)
            Graphs.add_edge!(parentmmb, Nmemb+1)
        end
    else
        if isnothing(parentmemb)
            newdigraph = Graphs.SimpleDiGraph(1)
            push!(ense.famtree.subDiGraphs, newdigraph)
            push!(ense.famtree.addresses, (length(ense.famtree.subDiGraphs), 1))
        else
            idigraph,pardigm = ense.famtree.addresses[parentmemb]
            digraph = ense.famtree.subDiGraphs[idigraph]
            Graphs.add_vertex!(digraph) #, pardigm, Graphs.nv(digraph))
            Graphs.add_edge!(digraph, pardigm, Nmemb+1)
            push!(ense.famtree.addresses, (idigraph,Graphs.nv(digraph))) #length(ense.famtree.subDiGraphs), 1))
        end
    end
end

function write_ensemble(ense::Ensemble, rootdir::String)
    jldopen(joinpath(rootdir, "ensemble.jld2"), "w") do f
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

function index_from_address(gg::Graphs.DiGraph, whorl::Int64, sibrank::Int64)
    ancestor = 1 # trunk
    (whorl==0) && (@assert sibrank==1) && (return 1)
    for wh = 1:whorl
        descendants = Graphs.outneighbors(gg, ancestor)
        ancestor = descendants[1] # need to ensure the first child is unperturbed 
    end
    return descendants[sibrank]
end

# ----------- Post-analysis convenience functions -------

function ssnaps_of_member(memb::EnsembleMember)
    ssnaps = memb.sime_init .+ collect(0:(memb.Nsnap-1))
    return ssnaps
end 
