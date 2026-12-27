DS_simdir_presuf = [
    "/Users/justinfinkel/scratch/resemble_output/TruncatedBurgersHopf/2026-12-25/01",
    "DirectSimulation/toff0o1_dtsn1o30"
]
exptdir = "/Users/justinfinkel/scratch/resemble_output/TruncatedBurgersHopf/2026-12-25/01"

NFr = "Float32" 

consmom = [true,true,false] # conserve [mean velocity, mean-square velocity, mean-cube velocity]
dtstep_numden = [1,60]
dtsnap_numden = [1,30]
toffset_numden = [0,1]

horizon_phys_numden = [45,1]
root_mingap_phys_numden = [45,1]
Nleaf_limit = 12


pert_wavenums = [6,7] #,6,8,10,12]
pert_scale = 0.05

qoinames = ["upt","urm","ugm","Ept","Erm","Egm"]
qoiname_target = "Ept"
qoitarget_cquantile = 0.01
