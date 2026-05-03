module Ensembles

import Graphs

struct EnsembleMember
    # TODO decide whether metadaata should be part of each node, or stored separately as a list as an attribute of the Ensemble class
    

mutable struct Ensemble 
    familytree::Graphs.SimpleDiGraphs{EnsembleMember}




end # module Ensemble
