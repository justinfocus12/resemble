DS_simdir_presuf = [
    "/Users/justinfinkel/scratch/pdestrian_output/KuramotoSivashinsky/2026-12-09/01",
    "DirectSimulation/toff0o1_dtsn1o30"
]
exptdir = "/Users/justinfinkel/scratch/pdestrian_output/KuramotoSivashinsky/2026-12-09/05"

NFr = "Float32" 

coefnames = [
    "Kx","Kg",   "Tainv","Gr",
]
coefcombos = [
    [8 ,3.5,       1   ,      1   ,     ],
    [8 ,3.5 ,       1   ,     1.5  ,     ], 
]

consmom = [true,true,false] # conserve [mean velocity, mean-square velocity, mean-cube velocity]
dtstep_numden = [1,60]
dtsnap_numden = [1,30]
toffset_numden = [0,1]

horizon_prepeak_phys_numden = [24,1]
horizon_postpeak_phys_numden = [6,1]
root_mingap_phys_numden = [15,1]
ast_phys_numden = [8,1] # advance split time 
astran_phys_numden = [0,1] # plus or minus on AST 
avgwindow_target_phys_numden = [0,1]
avgwindow_score_phys_numden = [0,1]
Nleaf_limit = 3
astprepeak = true


pert_wavenums = [6,7] 
pert_scale = 0.02

qoinames = [
            "upt", "upt_jac", # pointwise 
            "urm", "urm_jac", # regional-mean
            "ugm", "ugm_jac", # global-mean
            "Ept", "Ept_jac", # pointwise 
            "Erm", "Erm_jac", # regional-mean
            "Egm", "Egm_jac", # global-mean 
           ]
qoiname_target = "Ept"
qoiname_score = "Ept"
qoitarget_cquantile = 0.01 # default guess is 1-exp(-1/100) = 0.00995 # TODO recast this in terms of a timescale
Nscorelevels = 8
adaptive_scorelevels = true
splitfrac_numden = [1,2]
Nbran = 32
Nrun = 4
rngseed = 8337
